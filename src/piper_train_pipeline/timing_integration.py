"""Timing at CLI boundaries, after interpreter routing; no runtime backfill."""
from __future__ import annotations

import functools
import sys
from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path

from .common import load_config, read_json
from .settings import Settings

_CURRENT = ContextVar("pipeline_timing_session", default=None)
_WARNED = ContextVar("pipeline_timing_warning", default=False)


def update_current(**fields):
    _mutate("update", **fields)


def increment_current(**fields):
    _mutate("increment", **fields)


def finish_current(status, exit_code=0):
    _mutate("finish", status=status, exit_code=exit_code)


def _mutate(method, **fields):
    session = _CURRENT.get()
    if session is not None:
        try:
            getattr(session, method)(**fields)
        except Exception as error:
            if not _WARNED.get():
                print(f"Предупреждение: учёт времени неполон ({error}); основная операция продолжается.", file=sys.stderr)
                _WARNED.set(True)


def _option(argv, name):
    for index, value in enumerate(argv):
        if value.startswith(name + "="):
            return value.split("=", 1)[1]
        if value == name and index + 1 < len(argv):
            return argv[index + 1]
    return None


def _read(path):
    try:
        return read_json(path)
    except Exception:
        # Discovery is best-effort; the real stage reports its own input errors.
        return {}


@contextmanager
def _session(stage, voice, settings, fields):
    # Telemetry must not turn a successful synthesis into a failed sample, or
    # mask an application exception when closing an unavailable log directory.
    try:
        from .timing import TimingSession
        manager = TimingSession(stage=stage, voice_id=voice, settings=settings, **fields)
        session = manager.__enter__()
    except Exception as error:
        print(f"Предупреждение: учёт времени недоступен ({error}); операция продолжается.", file=sys.stderr)
        yield None
        return
    try:
        yield session
    except BaseException:
        exc_info = sys.exc_info()
        try:
            manager.__exit__(*exc_info)
        except Exception as error:
            print(f"Предупреждение: не удалось завершить timing-сессию ({error}).", file=sys.stderr)
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception as error:
            print(f"Предупреждение: не удалось завершить timing-сессию ({error}).", file=sys.stderr)


def _metadata(kind, argv, settings):
    stage = kind
    fields = {}
    voice = _option(argv, "--voice")
    if kind == "prepare":
        mode = _option(argv, "--source")
        stage = "generate" if mode == "generate" else "dataset_import"
        if mode == "generate" and voice:
            try:
                profile = load_config(settings.path("VOICES_DIR", "voices") / voice / "voice.yaml")
                voice = profile.get("voice_id") or voice
            except Exception:
                pass
        elif mode == "default":
            try:
                voice = voice or load_config(settings.root / "configs/datasets/default.yaml").get("voice_id")
            except Exception:
                pass
        elif mode == "import" and not voice and _option(argv, "--input"):
            source = settings.resolve(_option(argv, "--input"))
            voice = _read((source if source.is_dir() else source.parent) / "manifest.json").get("voice_id")
    if kind in ("prepare", "validate", "train"):
        dataset = _option(argv, "--dataset")
        if not dataset:
            dataset = f"{_option(argv, '--voice')}-ru-v1" if stage == "generate" and _option(argv, "--voice") else settings.get("DEFAULT_DATASET", "my_voice-ru-v1")
        path = settings.dataset(dataset)
        manifest = _read(path / "manifest.json")
        fields.update(dataset_id=manifest.get("dataset_id", path.name))
        if manifest.get("dataset_fingerprint"):
            fields["dataset_fingerprint"] = manifest["dataset_fingerprint"]
        voice = voice or manifest.get("voice_id")
    if kind in ("train", "resume", "export"):
        run_arg = _option(argv, "--run")
        if run_arg:
            run = settings.resolve(run_arg)
            meta = _read(run / "run.json")
            config = _read(run / "resolved_config.yaml")
            voice = meta.get("voice_id") or voice
            fields.update(run_id=meta.get("run_id", run.name), experiment_id=meta.get("experiment_id"))
            if config.get("dataset_path"):
                fields["dataset_id"] = Path(config["dataset_path"]).name
            fields["dataset_fingerprint"] = meta.get("dataset_fingerprint")
        else:
            fields.update(run_id=_option(argv, "--run-id"), experiment_id=_option(argv, "--experiment") or settings.get("DEFAULT_EXPERIMENT", "default"))
        if kind == "resume":
            stage = "train"
        if kind == "export":
            fields["export_id"] = _option(argv, "--export-id")
    if kind == "synthesize" and _option(argv, "--export"):
        meta = _read(settings.resolve(_option(argv, "--export")) / "manifest.json")
        voice = meta.get("voice_id")
        fields.update(export_id=meta.get("export_id"), run_id=meta.get("run", {}).get("run_id"))
    return stage, voice, {key: value for key, value in fields.items() if value is not None}


def timed_cli(kind):
    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            argv = kwargs.get("argv")
            if argv is None and args and isinstance(args[0], (list, tuple)):
                argv = args[0]
            argv = list(sys.argv[1:] if argv is None else argv)
            # A parent CLI (or batch) must not count child operations twice.
            if _CURRENT.get() is not None or any(flag in argv for flag in ("--help", "-h", "--dry-run", "--stop-dashboard")):
                return function(*args, **kwargs)
            settings = Settings()
            try:
                stage, voice, fields = _metadata(kind, argv, settings)
            except Exception:
                stage, voice, fields = kind, None, {}
            with _session(stage, voice, settings, fields) as session:
                token = _CURRENT.set(session)
                warned = _WARNED.set(False)
                try:
                    result = function(*args, **kwargs)
                    if isinstance(result, int) and result:
                        finish_current("failed", exit_code=result)
                    return result
                finally:
                    _CURRENT.reset(token)
                    _WARNED.reset(warned)
        return wrapped
    return decorate
