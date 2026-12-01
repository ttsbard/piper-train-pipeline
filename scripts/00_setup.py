"""Подготовка окружения: создание/проверка venv и установка зависимостей профиля.

Запуск:
    python scripts/00_setup.py [--profile core|train|generator|export]
                               [--venv ПУТЬ] [--python ПУТЬ] [--install] [--dry-run]

Без флагов настраивается профиль core в ./.venv (см. docs/pipeline_configuration.md).
"""

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _entry import main  # noqa: E402

if __name__ == "__main__":
    main("00")
