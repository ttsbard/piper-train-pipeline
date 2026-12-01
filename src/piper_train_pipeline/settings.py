"""Единая загрузка настроек: корень репозитория, ``.env``, пути venv и данных.

Контракт — ``docs/pipeline_configuration.md``:

- ``ROOT`` — корень репозитория (вычисляется от этого файла, а не от cwd);
- переменные процесса перекрывают ``.env``; пустое значение означает «не задано»;
- относительные пути разрешаются от корня репозитория, абсолютные — как есть;
- ``VENV_PATH`` по умолчанию ``./.venv``; пустой ``GENERATOR_VENV_PATH`` означает
  основное окружение (отдельный путь задаётся явно, если зависимости несовместимы);
- интерпретатор venv: ``<venv>/Scripts/python.exe`` на Windows, иначе ``<venv>/bin/python``.

Парсер ``.env`` — стандартная библиотека: понимает кавычки и комментарии, не
выполняет подстановку переменных и не исполняет содержимое файла.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Union

from .common import PipelineError, safe_id

ROOT = Path(__file__).resolve().parents[2]

_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

PATH_DEFAULTS = {
    "VOICES_DIR": "voices",
    "DATASETS_DIR": "datasets",
    "MODELS_DIR": "models",
    "CACHE_DIR": "cache",
    "RUNS_DIR": "runs",
    "EXPORTS_DIR": "exports",
}

PathLike = Union[str, os.PathLike]


def _clean_value(value: str, source: str, lineno: int) -> str:
    """Снять кавычки/встроенный комментарий; содержимое не интерпретируется."""
    if value[:1] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        if end == -1:
            raise PipelineError(f"{source}, строка {lineno}: незакрытая кавычка в значении.")
        rest = value[end + 1:].strip()
        if rest and not rest.startswith("#"):
            raise PipelineError(f"{source}, строка {lineno}: лишний текст после закрывающей кавычки.")
        return value[1:end]
    if " #" in value:  # встроенный комментарий возможен только вне кавычек
        value = value.split(" #", 1)[0].rstrip()
    return value


def parse_env_text(text: str, source: str = ".env") -> dict:
    """Разобрать текст ``.env``: строки ``KEY=VALUE``, кавычки, комментарии.

    Значения не интерполируются и не исполняются; пустое значение допустимо и
    означает «не задано» (используется встроенное значение по умолчанию).
    """
    values: dict = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.lower().startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            raise PipelineError(f"{source}, строка {lineno}: ожидается формат KEY=VALUE.")
        key, _, value = line.partition("=")
        key = key.strip()
        if not _ENV_KEY_RE.fullmatch(key):
            raise PipelineError(f"{source}, строка {lineno}: некорректное имя переменной {key!r}.")
        values[key] = _clean_value(value.strip(), source, lineno)
    return values


def venv_python(venv_dir: PathLike) -> Path:
    """Интерпретатор внутри каталога venv с учётом операционной системы."""
    venv_dir = Path(venv_dir)
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


class Settings:
    """Настройки одного запуска: ``.env`` + переменные процесса + встроенные значения."""

    def __init__(self, root: Optional[PathLike] = None, env_file: Optional[PathLike] = None) -> None:
        self.root = Path(root).expanduser().resolve() if root is not None else ROOT
        self.env_file = Path(env_file) if env_file is not None else self.root / ".env"
        if self.env_file.is_file():
            self._dotenv = parse_env_text(self.env_file.read_text(encoding="utf-8-sig"), str(self.env_file))
        else:
            self._dotenv = {}

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Значение-строка: переменные процесса → ``.env`` → default; пустое/отсутствующее → default."""
        candidate = os.environ[key] if key in os.environ else self._dotenv.get(key)
        return candidate if candidate is not None and candidate.strip() else default

    def resolve(self, value: PathLike) -> Path:
        """Относительный путь — от корня репозитория, абсолютный — как есть."""
        candidate = Path(str(value).strip()).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        return candidate

    def path(self, key: str, default: Optional[PathLike] = None) -> Optional[Path]:
        """Путь из настройки; пустое/отсутствующее значение → default (тоже от корня)."""
        raw = self.get(key)
        if raw is None:
            if default is None:
                return None
            return self.resolve(default)
        return self.resolve(raw)

    def boolean(self, key: str, default: bool = False) -> bool:
        """Логическое значение: 1/true/yes/on (без учёта регистра), иначе False."""
        raw = self.get(key)
        if raw is None:
            return default
        return raw.strip().lower() in _TRUE_VALUES

    def venv_dir(self, generator: bool = False) -> Path:
        """Каталог venv: GENERATOR_VENV_PATH → VENV_PATH → ``./.venv``.

        Отдельное окружение генератора включается явным ``GENERATOR_VENV_PATH``;
        пустое значение означает основное окружение.
        """
        if generator:
            raw = self.get("GENERATOR_VENV_PATH")
            if raw is not None:
                return self.resolve(raw)
        raw = self.get("VENV_PATH")
        if raw is not None:
            return self.resolve(raw)
        return self.root / ".venv"

    def python(self, generator: bool = False) -> Path:
        """Интерпретатор выбранного venv (может не существовать — проверяйте ``.exists()``)."""
        return venv_python(self.venv_dir(generator))

    def dataset(self, value: str) -> Path:
        """Каталог датасета: простой ID → ``DATASETS_DIR/<ID>``; явный путь — от корня репозитория."""
        text = str(value).strip()
        if not text:
            raise PipelineError("Не указан идентификатор или путь датасета.")
        if "/" in text or "\\" in text or Path(text).is_absolute() or Path(text).drive:
            return self.resolve(text)
        datasets_dir = self.path("DATASETS_DIR", PATH_DEFAULTS["DATASETS_DIR"])
        return datasets_dir / safe_id(text)
