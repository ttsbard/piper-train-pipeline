"""Pinned artifacts, atomic downloads, explicit local overrides."""
from __future__ import annotations

import argparse
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

from .common import PipelineError, read_json, sha256
from .settings import Settings


def registry(settings: Settings) -> dict:
    return read_json(settings.root / "configs/models.lock.json")["models"]


def checked_file(path: Path, entry: dict) -> bool:
    return (path.is_file() and path.stat().st_size == entry["size"]
            and sha256(path) == entry["sha256"])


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
            raise PipelineError(f"Нет модели: {path}. Запустите python scripts/02_download_models.py --for {'train' if name == 'piper-base' else 'generate'}; OFFLINE запрещает загрузку.")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        print(f"Загружаю {entry['size'] / 1e6:.1f} MB: {entry['url']}", flush=True)
        # Restart partial files: always verify the complete object before publishing.
        try:
            with urllib.request.urlopen(entry["url"], timeout=120) as source, part.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
        except (OSError, urllib.error.URLError) as exc:
            raise PipelineError(f"Загрузка не завершена: {path}: {exc}. Повторите команду.") from exc
        if not checked_file(part, entry):
            raise PipelineError(f"Ошибка целостности загрузки: {part}")
        os.replace(part, path)
    return target


def piper_paths(settings: Settings, *, download: bool = False) -> tuple[Path, Path]:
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
    base = ensure_model(settings, "piper-base", download=download)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузить и проверить закреплённые модели рядом с репозиторием")
    parser.add_argument("--for", dest="stage", choices=["train", "generate", "all"], default="train")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    if args.stage in ("train", "all"):
        if settings.get("PIPER_BASE_CHECKPOINT", "") or settings.get("PIPER_BASE_CONFIG", ""):
            print("Локальная пара:", *piper_paths(settings))
        else:
            ensure_model(settings, "piper-base", download=True, dry_run=args.dry_run)
    if args.stage in ("generate", "all"):
        if settings.get("GENERATOR_MODEL_PATH", ""):
            print("Локальная модель:", generator_path(settings))
        else:
            ensure_model(settings, "voxcpm2", download=True, dry_run=args.dry_run)
