"""Проверка окружения без изменений: интерпретатор, зависимости, пути, GPU.

Запуск:
    python scripts/01_doctor.py [--stage core|train|generate|export]

Коды выхода: 0 — готово; 1 — интерпретатор отсутствует/не запускается;
2 — не хватает зависимостей стадии.
"""

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _entry import main  # noqa: E402

if __name__ == "__main__":
    main("01")
