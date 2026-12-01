"""Bootstrap (setup): создание выбранного venv и установка зависимостей профиля.

До создания окружения работает на стандартной библиотеке и текущем интерпретаторе;
установка выполняется уже выбранным интерпретатором через ``python -m pip``.

Правила (``docs/pipeline_configuration.md``):
- каталога нет или он пуст → создать venv и поставить ``requirements/<профиль>.txt``;
- совместимый venv есть → переиспользовать, ничего не менять (обновление — ``--install``);
- непустой каталог без признаков venv → понятная ошибка, содержимое не трогается;
- ``--dry-run`` только печатает план команд и ничего не выполняет.

Файлы ``requirements/<профиль>.txt`` готовятся отдельным этапом плана (P0);
до их появления setup завершается понятной ошибкой, ничего не создавая.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from .common import PipelineError
from .settings import PathLike, Settings, venv_python

PROFILES = ("core", "train", "generator", "export")

DOCTOR_STAGE = {"core": "core", "train": "train", "generator": "generate", "export": "export"}

_STATE_HINTS = {
    "broken": (
        "Каталог {venv} похож на venv (есть pyvenv.cfg), но интерпретатора нет ({python}). "
        "Скрипт не удаляет окружения автоматически: пересоздайте venv вручную или укажите "
        "другой путь (--venv или VENV_PATH в .env)."
    ),
    "foreign": (
        "Каталог {venv} не пуст и не является venv (нет pyvenv.cfg) — содержимое не изменяется. "
        "Выберите другой путь (--venv или VENV_PATH в .env) или разберитесь с каталогом вручную."
    ),
}


def _format_cmd(cmd: list) -> str:
    parts = []
    for part in cmd:
        if part and (" " in str(part) or "\t" in str(part)):
            part = f'"{part}"'
        parts.append(str(part))
    return " ".join(parts)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="00_setup.py",
        description=(
            "Подготовка окружения: создать venv по выбранному пути и установить "
            "зависимости профиля из requirements/<профиль>.txt. Без флагов "
            "настраивается профиль core в ./.venv."
        ),
        epilog=(
            "Примеры:\n"
            "  python scripts/00_setup.py\n"
            "  python scripts/00_setup.py --profile train\n"
            "  python scripts/00_setup.py --profile generator\n"
            "  python scripts/00_setup.py --install --dry-run\n\n"
            "Существующее совместимое окружение не переустанавливается без --install."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="core",
        help="профиль зависимостей: файл requirements/<профиль>.txt (по умолчанию: core)",
    )
    parser.add_argument(
        "--venv",
        metavar="ПУТЬ",
        help="каталог venv (переопределяет VENV_PATH из .env); по умолчанию ./.venv",
    )
    parser.add_argument(
        "--python",
        metavar="ПУТЬ",
        help="интерпретатор, которым создаётся venv (по умолчанию — текущий python)",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="установить/обновить зависимости в существующем совместимом venv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="показать план действий, ничего не создавая и не устанавливая",
    )
    return parser


def _venv_state(venv_dir: Path) -> str:
    """Состояние каталога: missing | empty | venv | broken | foreign."""
    if not venv_dir.exists():
        return "missing"
    if not venv_dir.is_dir():
        return "foreign"
    if not any(venv_dir.iterdir()):
        return "empty"
    if (venv_dir / "pyvenv.cfg").is_file():
        return "venv" if venv_python(venv_dir).exists() else "broken"
    return "foreign"


def _resolve_base_python(python_arg: Optional[str]) -> Path:
    """Интерпретатор для создания venv: явный путь/имя или текущий python."""
    if not python_arg:
        return Path(sys.executable)
    candidate = Path(python_arg).expanduser()
    if not candidate.is_file():
        located = shutil.which(python_arg)
        if located is None:
            raise PipelineError(f"Указанный интерпретатор не найден: {python_arg}")
        candidate = Path(located)
    return candidate


def _ensure_requirements(reqs: Path) -> None:
    if not reqs.is_file():
        raise PipelineError(
            f"Файл зависимостей не найден: {reqs}. Файлы requirements/<профиль>.txt "
            "создаются отдельным этапом плана (P0): положите файл на место "
            "или выберите другой профиль (--profile)."
        )


def _create_venv(base_python: Path, venv_dir: Path) -> None:
    cmd = [str(base_python), "-m", "venv", str(venv_dir)]
    print(f"Создаю venv: {_format_cmd(cmd)}")
    try:
        proc = subprocess.run(cmd)
    except OSError as error:
        raise PipelineError(f"Не удалось запустить интерпретатор {base_python}: {error}") from error
    if proc.returncode != 0:
        raise PipelineError(
            f"Создание venv завершилось с кодом {proc.returncode}: {_format_cmd(cmd)}"
        )
    if not venv_python(venv_dir).exists():
        raise PipelineError(f"После создания venv интерпретатор не найден: {venv_python(venv_dir)}")


def _pip_install(python: Path, reqs: Path, upgrade: bool) -> None:
    cmd = [str(python), "-m", "pip", "install", "-r", str(reqs)]
    if upgrade:
        cmd.append("--upgrade")
    print(f"Устанавливаю зависимости: {_format_cmd(cmd)}")
    try:
        proc = subprocess.run(cmd)
    except OSError as error:
        raise PipelineError(f"Не удалось запустить {python}: {error}") from error
    if proc.returncode != 0:
        raise PipelineError(
            f"Установка зависимостей завершилась с кодом {proc.returncode}. "
            f"Проверьте сеть/настройки pip и содержимое файла {reqs}."
        )


def _compatibility(python: Path, reqs: Path, profile: str) -> list[str]:
    pinned = {}
    def collect(path):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("-r "):
                collect(path.parent / line[3:].strip())
            elif "==" in line and not line.startswith("#"):
                name, version = line.split("==", 1)
                pinned[name.split("[")[0]] = version
    collect(reqs)
    code = ("import sys,json,importlib.metadata as m\n"
            "result={'python':list(sys.version_info[:2]),'versions':{}}\n"
            "for name in json.loads(sys.argv[1]):\n"
            " try: result['versions'][name]=m.version(name)\n"
            " except m.PackageNotFoundError: result['versions'][name]=None\n"
            "print(json.dumps(result))\n")
    probe = subprocess.run([str(python), "-c", code, json.dumps(list(pinned))], capture_output=True, text=True)
    if probe.returncode:
        return ["выбранный интерпретатор не запускается"]
    try:
        info = json.loads(probe.stdout.strip().splitlines()[-1])
        problems = []
        if tuple(info["python"]) < (3, 11) or (profile != "core" and tuple(info["python"]) >= (3, 13)):
            problems.append("для train/generator/export нужен Python 3.11 или 3.12; core требует >=3.11")
        for name, version in pinned.items():
            actual = info["versions"].get(name)
            if not actual or actual.split("+")[0] != version:
                problems.append(f"{name}: нужен {version}, установлен {actual or 'нет'}")
        return problems
    except (ValueError, KeyError, IndexError, TypeError):
        return ["не удалось проверить версии в выбранном окружении"]


def main(argv: Optional[list] = None) -> int:
    """Точка входа setup; ошибки отдаёт через PipelineError (ловит common.run_cli)."""
    args = _build_parser().parse_args(argv)
    settings = Settings()

    profile = args.profile
    generator = profile == "generator"
    stage = DOCTOR_STAGE[profile]
    venv_dir = settings.resolve(args.venv) if args.venv else settings.venv_dir(generator)
    python = venv_python(venv_dir)
    reqs = settings.root / "requirements" / f"{profile}.txt"

    print(f"Профиль зависимостей: {profile}")
    print(f"Корень репозитория:  {settings.root}")
    print(f"Каталог venv:        {venv_dir}")
    print(f"Файл зависимостей:   {reqs}")

    state = _venv_state(venv_dir)
    need_create = state in ("missing", "empty")
    update_existing = state == "venv" and args.install

    if state in _STATE_HINTS:
        raise PipelineError(_STATE_HINTS[state].format(venv=venv_dir, python=python))

    if state == "venv" and not args.install:
        _ensure_requirements(reqs)
        problems = _compatibility(python, reqs, profile)
        if problems:
            raise PipelineError("Окружение несовместимо: " + "; ".join(problems) + f". Выберите другой VENV_PATH или setup --profile {profile} --install.")
        print("Совместимое окружение уже настроено — переиспользуем, ничего не меняем.")
        print(f"Обновить зависимости: python scripts/00_setup.py --profile {profile} --install")
        return 0

    base_python = _resolve_base_python(args.python) if need_create else None

    if args.dry_run:
        print("[dry-run] План действий (ничего не выполнено):")
        step = 1
        if need_create:
            print(f"  {step}. {_format_cmd([str(base_python), '-m', 'venv', str(venv_dir)])}")
            step += 1
        install_cmd = [str(python), "-m", "pip", "install", "-r", str(reqs)]
        if update_existing:
            install_cmd.append("--upgrade")
        print(f"  {step}. {_format_cmd(install_cmd)}")
        _ensure_requirements(reqs)
        print("[dry-run] Готово. Запустите без --dry-run, чтобы применить.")
        return 0

    if need_create:
        _ensure_requirements(reqs)
    if profile != "core":
        version_probe = subprocess.run([str(base_python if need_create else python), "-c",
                                        "import json,sys; print(json.dumps(list(sys.version_info[:2])))"],
                                       capture_output=True, text=True)
        try:
            version = tuple(json.loads(version_probe.stdout.strip()))
        except (ValueError, TypeError):
            raise PipelineError("Не удалось определить версию Python для выбранного окружения.")
        if version not in ((3, 11), (3, 12)):
            raise PipelineError("Для тяжёлых профилей выберите Python 3.11 или 3.12 через --python либо существующий venv.")
    if need_create:
        _create_venv(base_python, venv_dir)
    _ensure_requirements(reqs)
    _pip_install(python, reqs, upgrade=update_existing)
    if profile in ("train", "export"):
        from .native import ensure_alignment
        ensure_alignment(python, settings.path("CACHE_DIR", "cache"), offline=settings.boolean("OFFLINE", False))
    print(f"Готово. Дальше: python scripts/01_doctor.py --stage {stage}")
    return 0
