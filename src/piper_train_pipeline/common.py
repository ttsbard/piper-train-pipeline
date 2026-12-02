"""Общие утилиты пайплайна: ошибки, JSON, хеши, идентификаторы, конфиги, CLI-обёртка.

Модуль использует только стандартную библиотеку; PyYAML подключается лениво
и нужен только для YAML-конфигов (JSON разбирается без него).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class PipelineError(Exception):
    """Понятная ошибка пайплайна: попадает пользователю как «Ошибка: …» без traceback."""


def safe_id(value: str) -> str:
    """Проверить идентификатор (dataset_id, voice_id и т.п.) и вернуть его без изменений.

    Разрешены латинские буквы, цифры и знаки ``.``, ``_``, ``-``; первый символ —
    буква или цифра; ``.`` и ``..`` запрещены.
    """
    text = str(value)
    if not text or text in (".", "..") or not _ID_RE.fullmatch(text):
        raise PipelineError(
            f"Недопустимый идентификатор: {text!r}. Разрешены латинские буквы, цифры "
            "и знаки '.', '_', '-'; первый символ — буква или цифра (пример: my_voice-ru-v1)."
        )
    return text


def read_json(path: Path | str) -> Any:
    """Прочитать JSON-файл; битый JSON даёт PipelineError, отсутствие файла — FileNotFoundError."""
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise PipelineError(f"Некорректный JSON в файле {path}: {error}") from error


def write_json(path: Path | str, value: Any) -> None:
    """Атомарно записать JSON: временный файл в том же каталоге, затем os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(value, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def sha256(path: Path | str) -> str:
    """SHA-256 файла в шестнадцатеричной строке (файл читается порциями)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    """Текущее время UTC в ISO 8601, например ``2026-12-01T15:04:05+00:00``."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(path: Path | str) -> Any:
    """Загрузить конфиг JSON или YAML (JSON — валидный YAML).

    Сначала пробуется JSON; если не получилось, PyYAML импортируется лениво —
    JSON-конфиги работают на окружении без PyYAML (важно для bootstrap).
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        json_error = str(error)
    try:
        import yaml  # ленивый импорт: PyYAML не обязателен на этапе bootstrap
    except ImportError as error:
        raise PipelineError(
            f"Файл {path} не является корректным JSON ({json_error}); "
            "для чтения YAML установите PyYAML: pip install pyyaml"
        ) from error
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise PipelineError(f"Не удалось разобрать конфиг {path}: {error}") from error
    return {} if data is None else data


_T = TypeVar("_T")


def run_cli(function: Callable[[], _T]) -> _T:
    """Обёртка консольных команд: понятные сообщения вместо traceback.

    PipelineError/ValueError/FileNotFoundError → код 1, Ctrl+C → код 130,
    успешное выполнение возвращает результат функции как есть.
    """
    try:
        return function()
    except KeyboardInterrupt:
        print("\nПрервано пользователем (Ctrl+C).", file=sys.stderr)
        raise SystemExit(130) from None
    except (PipelineError, ValueError, OSError, ImportError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        raise SystemExit(1) from None
