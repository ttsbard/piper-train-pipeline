"""Pinned artifacts, atomic downloads, explicit local overrides."""
from __future__ import annotations

import argparse
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import PipelineError, read_json, sha256
from .settings import Settings

DEFAULT_PIPER_BASE = "irina"
PIPER_BASE_MODELS = {
    "irina": "piper-base",
    "ruslan": "piper-base-ruslan",
    "dmitri": "piper-base-dmitri",
}


def resolve_piper_base_key(base_name: str | None = None) -> str:
    """Преобразовать имя базы (irina|ruslan|dmitri) в ключ реестра models.lock.json."""
    chosen = (base_name or DEFAULT_PIPER_BASE).strip().lower()
    if chosen not in PIPER_BASE_MODELS:
        raise PipelineError(
            f"Неизвестный базовый чекпоинт Piper: {base_name!r}. "
            f"Доступны: {', '.join(PIPER_BASE_MODELS)}."
        )
    return PIPER_BASE_MODELS[chosen]


def registry(settings: Settings) -> dict:
    return read_json(settings.root / "configs/models.lock.json")["models"]


def checked_file(path: Path, entry: dict) -> bool:
    return (path.is_file() and path.stat().st_size == entry["size"]
            and sha256(path) == entry["sha256"])


_PARALLEL_THRESHOLD = 32 * 1024 * 1024
_CHUNK_PART_SIZE = 16 * 1024 * 1024
_PARALLEL_WORKERS = 8


def _print_progress(downloaded: int, total: int, started: float) -> None:
    elapsed = max(time.monotonic() - started, 1e-6)
    speed = downloaded / elapsed / (1024 * 1024)
    pct = (downloaded * 100.0 / total) if total else 0.0
    print(
        f"\r  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%) — {speed:.1f} MB/s",
        end="",
        flush=True,
    )


def _download_single(url: str, part: Path, total: int) -> None:
    with urllib.request.urlopen(url, timeout=120) as source, part.open("wb") as out:
        downloaded = 0
        started = time.monotonic()
        last_report = started
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if now - last_report >= 1.0 or downloaded >= total:
                _print_progress(downloaded, total, started)
                last_report = now
        print(flush=True)


def _download_parallel(url: str, part: Path, total: int, workers: int = _PARALLEL_WORKERS) -> bool:
    """Скачать файл в несколько HTTP Range-потоков; возвращает False, если сервер не отдал 206."""
    probe_req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(probe_req, timeout=30) as probe:
        if getattr(probe, "status", None) != 206:
            return False

    with part.open("wb") as out:
        out.truncate(total)

    ranges = [(start, min(start + _CHUNK_PART_SIZE - 1, total - 1)) for start in range(0, total, _CHUNK_PART_SIZE)]
    lock = threading.Lock()
    downloaded = 0
    started = time.monotonic()
    last_report = [started]

    def fetch_part(bounds: tuple[int, int]) -> None:
        nonlocal downloaded
        start, end = bounds
        expected = end - start + 1
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            if getattr(resp, "status", None) != 206:
                raise PipelineError(f"Сервер вернул статус {getattr(resp, 'status', '?')} вместо 206 для Range.")
            with part.open("r+b") as out:
                out.seek(start)
                remaining = expected
                while remaining > 0:
                    data = resp.read(min(1024 * 1024, remaining))
                    if not data:
                        raise PipelineError("Преждевременный обрыв потока при загрузке фрагмента.")
                    out.write(data)
                    remaining -= len(data)
                    with lock:
                        downloaded += len(data)
                        now = time.monotonic()
                        if now - last_report[0] >= 1.0 or downloaded >= total:
                            _print_progress(downloaded, total, started)
                            last_report[0] = now

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch_part, ranges))
    print(flush=True)
    return True


def _download_file(url: str, part: Path, total: int) -> None:
    if url.startswith(("http://", "https://")) and total >= _PARALLEL_THRESHOLD:
        if _download_parallel(url, part, total):
            return
    _download_single(url, part, total)


def ensure_model(settings: Settings, name: str, *, download: bool = False,
                 dry_run: bool = False) -> Path:
    item = registry(settings)[name]
    target = settings.path("MODELS_DIR", "models") / item["directory"]
    for entry in item["files"]:
        path = target / entry["path"]
        if checked_file(path, entry):
            print(f"Проверено: {path}")
            continue
        if path.exists():
            raise PipelineError(f"Не совпадает размер/SHA256: {path}. Переместите повреждённый файл и повторите загрузку.")
        if dry_run:
            print(f"Нужна загрузка: {entry['size'] / 1e6:.1f} MB -> {path}")
            continue
        if settings.boolean("OFFLINE", False) or not download:
            hint_stage = "train" if name.startswith("piper-base") else "generate"
            raise PipelineError(f"Нет модели: {path}. Запустите python scripts/02_download_models.py --for {hint_stage}; OFFLINE запрещает загрузку.")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        print(f"Загружаю {entry['size'] / 1e6:.1f} MB: {entry['url']}", flush=True)
        # Restart partial files: always verify the complete object before publishing.
        try:
            _download_file(entry["url"], part, entry["size"])
        except (OSError, urllib.error.URLError) as exc:
            raise PipelineError(f"Загрузка не завершена: {path}: {exc}. Повторите команду.") from exc
        if not checked_file(part, entry):
            raise PipelineError(f"Ошибка целостности загрузки: {part}")
        os.replace(part, path)
    return target


def piper_paths(settings: Settings, *, download: bool = False, base_name: str | None = None) -> tuple[Path, Path]:
    explicit_ckpt = settings.get("PIPER_BASE_CHECKPOINT", "")
    explicit_config = settings.get("PIPER_BASE_CONFIG", "")
    if bool(explicit_ckpt) != bool(explicit_config):
        raise PipelineError("Задайте вместе PIPER_BASE_CHECKPOINT и PIPER_BASE_CONFIG либо оставьте оба пустыми.")
    if explicit_ckpt:
        paths = (settings.path("PIPER_BASE_CHECKPOINT"), settings.path("PIPER_BASE_CONFIG"))
        for path in paths:
            if not path.is_file():
                raise PipelineError(f"Явно заданный файл отсутствует: {path}")
        return paths
    key = resolve_piper_base_key(base_name or settings.get("PIPER_BASE", ""))
    base = ensure_model(settings, key, download=download)
    return base / "base.ckpt", base / "config.json"


def generator_path(settings: Settings, *, download: bool = False) -> Path:
    if settings.get("GENERATOR_MODEL_PATH", ""):
        path = settings.path("GENERATOR_MODEL_PATH")
        if not path.is_dir() or not (path / "config.json").is_file():
            raise PipelineError(f"Нет выбранной локальной модели генератора: {path}")
        required = ("audiovae.pth", "tokenizer.json", "tokenizer_config.json")
        missing = [name for name in required if not (path / name).is_file()]
        if not any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
            missing.append("model.safetensors / pytorch_model.bin")
        if missing:
            raise PipelineError(f"Неполная модель генератора {path}: нет {', '.join(missing)}. Исправьте GENERATOR_MODEL_PATH.")
        return path
    return ensure_model(settings, "voxcpm2", download=download)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="Загрузить и проверить закреплённые модели рядом с репозиторием")
    parser.add_argument("--for", dest="stage", choices=["train", "generate", "all"], default="train")
    parser.add_argument("--base", choices=tuple(PIPER_BASE_MODELS), default=None,
                        help="базовый русский чекпоинт Piper: irina (жен., по умолчанию), ruslan или dmitri (муж.)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    settings = Settings()
    if args.stage in ("train", "all"):
        if settings.get("PIPER_BASE_CHECKPOINT", "") or settings.get("PIPER_BASE_CONFIG", ""):
            print("Локальная пара:", *piper_paths(settings))
        else:
            key = resolve_piper_base_key(args.base or settings.get("PIPER_BASE", ""))
            ensure_model(settings, key, download=True, dry_run=args.dry_run)
    if args.stage in ("generate", "all"):
        if settings.get("GENERATOR_MODEL_PATH", ""):
            print("Локальная модель:", generator_path(settings))
        else:
            ensure_model(settings, "voxcpm2", download=True, dry_run=args.dry_run)
    return 0
