"""Per-voice timing sessions persisted as one JSON file per session.

Failures to persist timing data must never break the application: every
storage error is reported once and timing is simply disabled afterwards.
"""

from __future__ import annotations

import atexit
import os
import re
import socket
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from pathlib import Path

from .common import write_json, safe_id
from .settings import Settings

SCHEMA_VERSION = 1
DEFAULT_TIMING_DIR = os.path.join("logs", "timing")
_WRITE_INTERVAL_SECONDS = 1.0

_ALLOWED_FIELDS = (
    "dataset_id",
    "dataset_fingerprint",
    "run_id",
    "experiment_id",
    "export_id",
    "parent_session_id",
    "exit_code",
    "error_type",
    "completed_items",
    "skipped_items",
    "failed_items",
    "audio_seconds",
    "start_global_step",
    "end_global_step",
)

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _safe_component(value: Optional[str], fallback: str) -> str:
    component = _SAFE_RE.sub("_", (value or "").strip().lower()).strip("._-")
    return component or fallback


def local_host_id() -> str:
    """Best-effort stable-ish identifier for this host (no secrets)."""
    for env_var in ("COMPUTERNAME", "HOSTNAME"):
        value = os.environ.get(env_var)
        if value:
            return _safe_component(value, "unknown-host")
    try:
        return _safe_component(socket.gethostname(), "unknown-host")
    except Exception:
        return "unknown-host"


def process_identity(pid: Optional[int] = None) -> Optional[str]:
    """Best-effort process start time identity, or None if unavailable."""
    pid = os.getpid() if pid is None else pid
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            k32.GetProcessTimes.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return None
            try:
                create_time = wintypes.FILETIME()
                exit_time = wintypes.FILETIME()
                kernel_time = wintypes.FILETIME()
                user_time = wintypes.FILETIME()
                if not k32.GetProcessTimes(
                    handle,
                    ctypes.byref(create_time),
                    ctypes.byref(exit_time),
                    ctypes.byref(kernel_time),
                    ctypes.byref(user_time),
                ):
                    return None
                return f"win:{pid}:{(create_time.dwHighDateTime << 32) | create_time.dwLowDateTime}"
            finally:
                k32.CloseHandle(handle)
        # Linux: process start time (field 22) from /proc, jiffies since boot.
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read()
        start_ticks = stat.rsplit(b")", 1)[1].split()[19]
        try:
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            return f"linux:{boot}:{pid}:{start_ticks.decode()}"
        except Exception:
            return f"linux:{pid}:{start_ticks.decode()}"
    except Exception:
        return None


def timing_dir(settings: Optional[Settings] = None) -> Path:
    return (settings or Settings()).path("TIMING_DIR", DEFAULT_TIMING_DIR)


class TimingSession:
    """Context manager measuring elapsed time for a pipeline stage.

    Usage::

        with TimingSession("train", voice_id="my_voice") as session:
            session.increment(completed_items=1)
    """

    def __init__(
        self,
        stage: str,
        voice_id: Optional[str] = None,
        settings: Optional[Settings] = None,
        heartbeat_seconds: float = 15.0,
        **fields: Any,
    ) -> None:
        self.stage = stage
        self.voice_id = voice_id
        self.settings = settings
        self.heartbeat_seconds = max(float(heartbeat_seconds), 1.0)
        self.session_id = str(uuid.uuid4())
        self._lock = threading.RLock()
        self._start_monotonic = time.monotonic()
        self._started = _utc_now_iso()
        self._finished = False
        self._measured = True
        self._warned = False
        self._stop_event = threading.Event()
        self._record: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "stage": stage,
            "voice_id": voice_id,
            "session_id": self.session_id,
            "status": "running",
            "elapsed_seconds": 0.0,
            "started_at_utc": self._started,
            "finished_at_utc": None,
            "heartbeat_at_utc": self._started,
            "measured": True,
            "host_id": local_host_id(),
            "pid": os.getpid(),
            "process_identity": process_identity(),
        }
        for key, value in fields.items():
            if key in _ALLOWED_FIELDS:
                self._record[key] = value
        base = timing_dir(settings)
        if voice_id:
            subdir = Path(base) / "voices" / safe_id(voice_id)
        else:
            subdir = Path(base) / "project"
        self.path = Path(subdir) / f"{self.session_id}.json"
        self._thread = threading.Thread(
            target=self._heartbeat_loop, name="timing-heartbeat", daemon=True
        )
        self._thread.start()
        self._flush(force=True)
        atexit.register(self._atexit_finish)

    # -- public API ---------------------------------------------------

    def __enter__(self) -> "TimingSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if isinstance(exc, KeyboardInterrupt):
            self.finish(status="interrupted", exit_code=130, error_type=exc_type.__name__)
        elif isinstance(exc, SystemExit):
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            self.finish(status="completed" if code == 0 else "failed", exit_code=code, error_type=exc_type.__name__)
        elif exc_type is not None:
            self.finish(status="failed", exit_code=1, error_type=exc_type.__name__)
        else:
            self.finish()
        return False  # never suppress

    @property
    def data(self):
        with self._lock:
            return dict(self._record)

    def update(self, **fields: Any) -> None:
        with self._lock:
            if self._finished:
                return
            for key, value in fields.items():
                if key in _ALLOWED_FIELDS:
                    self._record[key] = value
            self._flush()

    def increment(self, **fields: Any) -> None:
        with self._lock:
            if self._finished:
                return
            for key, value in fields.items():
                if key in _ALLOWED_FIELDS:
                    current = self._record.get(key) or 0
                    if isinstance(value, (int, float)) and isinstance(current, (int, float)):
                        self._record[key] = current + value
                    else:
                        self._record[key] = value
            self._flush()

    def finish(self, status: str = "completed", exit_code: int = 0, **fields: Any) -> None:
        """Idempotently finalize the session record."""
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self._stop_event.set()
            self._record["status"] = status
            self._record["exit_code"] = exit_code
            for key, value in fields.items():
                if key in _ALLOWED_FIELDS:
                    self._record[key] = value
            self._record["elapsed_seconds"] = round(time.monotonic() - self._start_monotonic, 3)
            self._record["finished_at_utc"] = _utc_now_iso()
            self._record["heartbeat_at_utc"] = self._record["finished_at_utc"]
            self._flush(force=True)
            print(
                f"[timing] stage={self.stage!r} voice={self.voice_id!r} "
                f"status={status} elapsed={self._record['elapsed_seconds']}s "
                f"({self.path})"
            )
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=1)
        atexit.unregister(self._atexit_finish)
        if self.voice_id and self._measured:
            try:
                from .time_report import summarize
                totals = summarize(settings=self.settings, voice_id=self.voice_id)["voices"].get(self.voice_id)
                if totals:
                    print(f"[timing] По записанным сессиям {self.voice_id}: обучение {totals['train_seconds']:.1f} с; все стадии {totals['total_seconds']:.1f} с.")
            except Exception:
                pass  # The detailed report remains available separately.

    # -- internals ----------------------------------------------------

    def _atexit_finish(self) -> None:
        if not self._finished:
            self.finish(status="interrupted")

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.heartbeat_seconds):
            with self._lock:
                if self._finished:
                    return
                self._record["heartbeat_at_utc"] = _utc_now_iso()
                self._record["elapsed_seconds"] = round(
                    time.monotonic() - self._start_monotonic, 3
                )
                self._flush()

    def _flush(self, force: bool = False) -> None:
        if not self._measured:
            return
        now = time.monotonic()
        last = getattr(self, "_last_write", None)
        if not force and last is not None and (now - last) < _WRITE_INTERVAL_SECONDS:
            return
        self._last_write = now
        if not self._finished:
            self._record["elapsed_seconds"] = round(now - self._start_monotonic, 3)
            self._record["heartbeat_at_utc"] = _utc_now_iso()
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            write_json(self.path, dict(self._record))
        except Exception as exc:
            self._measured = False
            self._record["measured"] = False
            if not self._warned:
                self._warned = True
                print(f"[timing] Учёт времени неполон: не удалось записать {self.path}: {exc}", file=sys.stderr)
