"""Единая точка входа стадий: подключает ``src`` и перенаправляет запуск в venv.

Каждая обёртка ``scripts/NN_*.py`` вызывает ``main("<NN>")``. Логика:

- ``src`` добавляется в ``sys.path``, затем импортируется модуль стадии;
- номер стадии (``"05"``) или имя (``"train"``, карта STAGE_ALIASES) равнозначны;
- setup (00) и doctor (01) всегда работают текущим интерпретатором;
- остальные стадии запускаются выбранным в ``.env`` venv-Python: если текущий
  интерпретатор другой — выполнение перенаправляется в подпроцесс **один раз**;
  повторное перенаправление исключено переменной-стражем ``PIPER_PIPELINE_INNER``;
- ``--help`` и ``--dry-run`` не требуют окружения;
- подготовка датасета с ``--source generate`` использует окружение генератора
  (``GENERATOR_VENV_PATH``), остальные стадии — основное;
- если venv не настроен, печатается понятная подсказка и команда исправления.

Карта стадий (модули 02+ появляются по мере реализации плана):
    00 bootstrap.main   01 doctor.main      02 models.main
    03 datasets.main_prepare                04 datasets.main_validate
    05 training.main_train                  06 training.main_resume
    07 exporting.main                       08 exporting.main_synthesize
    09 batch.main
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

INNER_ENV = "PIPER_PIPELINE_INNER"

STAGES = {
    "convert-reference": ("piper_train_pipeline.references", "main"),
    "00": ("piper_train_pipeline.bootstrap", "main"),
    "01": ("piper_train_pipeline.doctor", "main"),
    "02": ("piper_train_pipeline.models", "main"),
    "03": ("piper_train_pipeline.datasets", "main_prepare"),
    "04": ("piper_train_pipeline.datasets", "main_validate"),
    "05": ("piper_train_pipeline.training", "main_train"),
    "06": ("piper_train_pipeline.training", "main_resume"),
    "07": ("piper_train_pipeline.exporting", "main"),
    "08": ("piper_train_pipeline.exporting", "main_synthesize"),
    "09": ("piper_train_pipeline.batch", "main"),
    "10": ("piper_train_pipeline.time_report", "main"),
}

NO_VENV_STAGES = frozenset({"00", "01", "10", "convert-reference"})

# Канонические ключи карты — числовые. Обёртки стадий могут передавать как
# номер ("05"), так и имя стадии — все имена сведены к номерам здесь.
STAGE_ALIASES = {
    "setup": "00",
    "doctor": "01",
    "models": "02",
    "prepare": "03",
    "validate": "04",
    "train": "05",
    "resume": "06",
    "export": "07",
    "synthesize": "08",
    "batch": "09",
    "report": "10",
}


def _insert_src() -> None:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))


def _needs_venv(stage: str, argv: list) -> bool:
    """Обычные стадии требуют окружения; setup/doctor и --help/--dry-run — нет."""
    if stage in NO_VENV_STAGES:
        return False
    if "--help" in argv or "-h" in argv or "--dry-run" in argv:
        return False
    return True


def _arg_value(argv: list, flag: str):
    """Значение флага в формах ``--flag значение`` и ``--flag=значение`` (или None)."""
    prefix = flag + "="
    for index, item in enumerate(argv):
        if item == flag and index + 1 < len(argv):
            return argv[index + 1]
        if item.startswith(prefix):
            return item[len(prefix):]
    return None


def _wants_generator(stage: str, argv: list) -> bool:
    """Окружение генератора — подготовка датасета с ``--source generate`` или с ``--voice`` без ``--source``/``--input``."""
    if stage != "03":
        return False
    source = (_arg_value(argv, "--source") or "").strip().lower()
    if source:
        return source == "generate"
    return _arg_value(argv, "--voice") is not None and _arg_value(argv, "--input") is None


def _same_executable(python: Path) -> bool:
    """Совпадает ли выбранный интерпретатор с текущим (без разворота symlink venv)."""
    if not sys.executable:
        return False
    current = os.path.normcase(os.path.abspath(sys.executable))
    target = os.path.normcase(os.path.abspath(str(python)))
    return current == target


def _report_missing_python(python: Path, generator: bool) -> None:
    print(f"Выбранное окружение не найдено: {python}", file=sys.stderr)
    print("Обычные стадии выполняются выбранным интерпретатором и не устанавливают пакеты.", file=sys.stderr)
    print("Выполните настройку, например:", file=sys.stderr)
    print("    python scripts/00_setup.py", file=sys.stderr)
    if generator:
        print("Для генератора:", file=sys.stderr)
        print("    python scripts/00_setup.py --profile generator", file=sys.stderr)
        print("или задайте GENERATOR_VENV_PATH в .env (пусто — основное окружение).", file=sys.stderr)


def _relaunch(python: Path) -> None:
    """Перенаправить запуск в выбранный интерпретатор (один раз) и передать код выхода."""
    script = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else None
    if script is None:
        print("Не удалось определить путь скрипта для перенаправления запуска.", file=sys.stderr)
        raise SystemExit(1)
    cmd = [str(python), str(script), *sys.argv[1:]]
    env = dict(os.environ)
    env[INNER_ENV] = "1"  # страж: внутренний запуск повторно не перенаправляется
    print(f"Перенаправляю запуск в выбранное окружение: {python}", flush=True)
    try:
        proc = subprocess.run(cmd, env=env)
    except OSError as error:
        print(f"Не удалось запустить выбранный интерпретатор {python}: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    raise SystemExit(proc.returncode)


def _enter_venv(stage: str, argv: list) -> None:
    from piper_train_pipeline.settings import Settings

    generator = _wants_generator(stage, argv)
    python = Settings().python(generator=generator)
    if os.environ.get(INNER_ENV) == "1":
        return  # уже внутри выбранного интерпретатора — защита от повторного перенаправления
    if not python.exists():
        _report_missing_python(python, generator)
        raise SystemExit(1)
    if _same_executable(python):
        return
    _relaunch(python)


def main(stage: str) -> None:
    """Маршрутизатор стадий; вызывается обёртками ``scripts/NN_*.py``.

    Принимает номер стадии (``"05"``) или имя (``"train"`` — см. STAGE_ALIASES).
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    _insert_src()
    stage = str(stage)
    stage = STAGE_ALIASES.get(stage, stage)
    spec = STAGES.get(stage)
    if spec is None:
        print(
            f"Неизвестная стадия: {stage!r}. Доступны номера: {', '.join(sorted(STAGES))}; "
            f"имена: {', '.join(sorted(STAGE_ALIASES))}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    from piper_train_pipeline.common import PipelineError, run_cli
    def dispatch():
        argv = sys.argv[1:]
        if _needs_venv(stage, argv):
            _enter_venv(stage, argv)
        module_name, func_name = spec
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            raise PipelineError(f"Не хватает модуля {error.name!r}. Выполните setup нужного профиля.") from error
        func = getattr(module, func_name, None)
        if not callable(func):
            raise PipelineError(f"В модуле {module_name} нет функции {func_name}.")
        return func()
    result = run_cli(dispatch)
    if isinstance(result, int) and result != 0:
        raise SystemExit(result)
