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
import os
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

TORCH_BACKENDS = ("auto", "cpu", "cu126", "cu128", "cu129", "cu130")
PYTORCH_WHL_BASE = "https://download.pytorch.org/whl"
PYPI_SIMPLE_URL = "https://pypi.org/simple"
TORCH_CUDA_PACKAGES = ("torch", "torchaudio", "torchvision")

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
    parser.add_argument(
        "--all",
        action="store_true",
        help="полная настройка с нуля: .env из .env.example, окружения train и generator, загрузка моделей и проверка",
    )
    parser.add_argument(
        "--base",
        choices=("irina", "ruslan", "dmitri"),
        default=None,
        help="базовый русский чекпоинт Piper для --all: irina (жен., по умолчанию), ruslan или dmitri (муж.)",
    )
    parser.add_argument(
        "--cuda",
        choices=TORCH_BACKENDS,
        default=None,
        help=(
            "вариант сборки PyTorch: auto (по умолчанию — подобрать CUDA под драйвер NVIDIA "
            "на Windows), cpu или явный индекс cu126/cu128/cu129/cu130"
        ),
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


def _find_compatible_python() -> Optional[Path]:
    """Поискать установленный Python 3.11 или 3.12 (py launcher на Windows или python3.1x в PATH)."""
    py_launcher = shutil.which("py")
    if py_launcher:
        for ver in ("-3.11", "-3.12"):
            probe = subprocess.run(
                [py_launcher, ver, "-c", "import sys; print(sys.executable)"],
                capture_output=True,
                text=True,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                candidate = Path(probe.stdout.strip().splitlines()[-1])
                if candidate.is_file():
                    return candidate
    for name in ("python3.11", "python3.12"):
        located = shutil.which(name)
        if located:
            return Path(located)
    return None


def _resolve_base_python(python_arg: Optional[str], *, profile: str = "core") -> Path:
    """Интерпретатор для создания venv: явный путь/имя, текущий python или найденный 3.11/3.12."""
    if not python_arg:
        if profile != "core" and sys.version_info[:2] not in ((3, 11), (3, 12)):
            found = _find_compatible_python()
            if found is not None:
                print(f"Текущий Python {sys.version_info[0]}.{sys.version_info[1]} не подходит; использую найденный: {found}")
                return found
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


def _parse_pinned_requirements(reqs: Path) -> list[tuple[str, str, str]]:
    """Собрать закреплённые зависимости ``(name, version, marker)`` с учётом ``-r``."""
    entries: list[tuple[str, str, str]] = []

    def collect(path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("-r "):
                collect(path.parent / line[3:].strip())
            elif "==" in line and not line.startswith("#"):
                spec, _, marker = line.partition(";")
                name, version = spec.strip().split("==", 1)
                entries.append((name.split("[")[0].strip(), version.strip(), marker.strip()))

    collect(reqs)
    return entries


def _pinned_torch_packages(entries: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """Вернуть ``[(pkg, version), ...]`` для пакетов семейства PyTorch из манифеста."""
    seen: dict[str, str] = {}
    for name, version, _ in entries:
        if name in TORCH_CUDA_PACKAGES and name not in seen:
            seen[name] = version
    return list(seen.items())


def _find_nvidia_smi() -> Optional[str]:
    located = shutil.which("nvidia-smi")
    if located:
        return located
    if os.name == "nt":
        for candidate in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        ):
            if candidate.is_file():
                return str(candidate)
    return None


def _detect_windows_cuda_tag() -> Optional[str]:
    """Определить подходящий индекс PyTorch CUDA (cu128/cu126) по драйверу NVIDIA на Windows."""
    nvidia_smi = _find_nvidia_smi()
    if not nvidia_smi:
        return None
    try:
        probe = subprocess.run(
            [nvidia_smi],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if probe.returncode != 0:
        return None
    output = probe.stdout or ""
    match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)", output)
    if match:
        driver_cuda = (int(match.group(1)), int(match.group(2)))
        if driver_cuda >= (12, 8):
            print(f"Обнаружен драйвер NVIDIA (CUDA {driver_cuda[0]}.{driver_cuda[1]}) — выбираю сборку PyTorch: cu128")
            return "cu128"
        if driver_cuda >= (12, 6):
            print(f"Обнаружен драйвер NVIDIA (CUDA {driver_cuda[0]}.{driver_cuda[1]}) — выбираю сборку PyTorch: cu126")
            return "cu126"
        print(
            f"Внимание: драйвер NVIDIA поддерживает только CUDA {driver_cuda[0]}.{driver_cuda[1]} "
            "(< 12.6). Обновите драйвер NVIDIA для GPU-ускорения; пока ставлю CPU-сборку PyTorch.",
            file=sys.stderr,
        )
        return None
    if "NVIDIA" in output:
        print("Обнаружена видеокарта NVIDIA — выбираю сборку PyTorch: cu128")
        return "cu128"
    return None


def _resolve_torch_backend(
    cuda_arg: Optional[str],
    settings: Settings,
    *,
    has_torch: bool,
) -> tuple[Optional[str], bool]:
    """Вернуть ``(backend_tag, explicit)``: ``'cu128'``/``'cpu'``/``None`` и был ли выбор явным."""
    if not has_torch:
        return None, False
    raw = (cuda_arg or settings.get("TORCH_CUDA", "") or "auto").strip().lower()
    if raw not in TORCH_BACKENDS:
        raise PipelineError(
            f"Неизвестный режим TORCH_CUDA/--cuda: {raw!r}. "
            f"Допустимы: {', '.join(TORCH_BACKENDS)}."
        )
    explicit = raw != "auto"
    if raw == "cpu":
        return ("cpu" if explicit else None), explicit
    if raw.startswith("cu"):
        return raw, True
    if settings.get("TRAIN_DEVICE", "auto").strip().lower() == "cpu":
        return None, False
    if os.name == "nt":
        return _detect_windows_cuda_tag(), False
    return None, False


def _torch_backend_cmd(python: Path, torch_pkgs: list[tuple[str, str]], backend: str) -> list[str]:
    specs = [f"{name}=={version}+{backend}" for name, version in torch_pkgs]
    return [
        str(python),
        "-m",
        "pip",
        "install",
        "--index-url",
        f"{PYTORCH_WHL_BASE}/{backend}",
        "--extra-index-url",
        PYPI_SIMPLE_URL,
        *specs,
    ]


def _pip_install_torch_backend(python: Path, torch_pkgs: list[tuple[str, str]], backend: str) -> None:
    cmd = _torch_backend_cmd(python, torch_pkgs, backend)
    print(f"Устанавливаю PyTorch ({backend}): {_format_cmd(cmd)}")
    try:
        proc = subprocess.run(cmd)
    except OSError as error:
        raise PipelineError(f"Не удалось запустить {python}: {error}") from error
    if proc.returncode != 0:
        raise PipelineError(
            f"Установка PyTorch ({backend}) завершилась с кодом {proc.returncode}. "
            "Проверьте сеть или передайте --cuda cpu, если установка идёт без GPU."
        )


def _pip_install(
    python: Path,
    reqs: Path,
    upgrade: bool,
    *,
    extra_index_url: Optional[str] = None,
) -> None:
    cmd = [str(python), "-m", "pip", "install", "-r", str(reqs)]
    if extra_index_url:
        cmd.extend(["--extra-index-url", extra_index_url])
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


def _marker_matches(marker: str, py_ver: tuple[int, int]) -> bool:
    """Проверить простой маркер вида ``python_version < "3.12"``."""
    if not marker:
        return True
    match = re.fullmatch(r'python_version\s*(<=|>=|<|>|==)\s*["\'](\d+)\.(\d+)["\']', marker.strip())
    if not match:
        return True
    op, maj, min_ = match.group(1), int(match.group(2)), int(match.group(3))
    target = (maj, min_)
    return {
        "<": py_ver < target,
        "<=": py_ver <= target,
        ">": py_ver > target,
        ">=": py_ver >= target,
        "==": py_ver == target,
    }[op]


def _compatibility(
    python: Path,
    reqs: Path,
    profile: str,
    *,
    torch_backend: Optional[str] = None,
    explicit_backend: bool = False,
) -> list[str]:
    entries = _parse_pinned_requirements(reqs)
    names = list(dict.fromkeys(name for name, _, _ in entries))
    code = (
        "import sys,json,importlib.metadata as m\n"
        "result={'python':list(sys.version_info[:2]),'versions':{},'torch_cuda':None,'torch_ver_full':None}\n"
        "names=json.loads(sys.argv[1])\n"
        "for name in names:\n"
        " try: result['versions'][name]=m.version(name)\n"
        " except m.PackageNotFoundError: result['versions'][name]=None\n"
        "if 'torch' in names and result['versions'].get('torch'):\n"
        " try:\n"
        "  import importlib.util as u, pathlib\n"
        "  spec=u.find_spec('torch')\n"
        "  if spec and spec.origin:\n"
        "   vp=pathlib.Path(spec.origin).with_name('version.py')\n"
        "   if vp.is_file():\n"
        "    ns={}; exec(vp.read_text(encoding='utf-8'), ns)\n"
        "    result['torch_cuda']=ns.get('cuda'); result['torch_ver_full']=ns.get('__version__')\n"
        " except Exception: pass\n"
        "print(json.dumps(result))\n"
    )
    probe = subprocess.run([str(python), "-c", code, json.dumps(names)], capture_output=True, text=True)
    if probe.returncode:
        return ["выбранный интерпретатор не запускается"]
    try:
        info = json.loads(probe.stdout.strip().splitlines()[-1])
        py_ver = tuple(info["python"])
        problems = []
        if py_ver < (3, 11) or (profile != "core" and py_ver >= (3, 13)):
            problems.append("для train/generator/export нужен Python 3.11 или 3.12; core требует >=3.11")
        for name, version, marker in entries:
            if not _marker_matches(marker, py_ver):
                continue
            actual = info["versions"].get(name)
            if not actual or actual.split("+")[0] != version:
                problems.append(f"{name}: нужен {version}, установлен {actual or 'нет'}")
        if not problems and "torch" in names and torch_backend:
            torch_cuda = info.get("torch_cuda")
            torch_ver_full = info.get("torch_ver_full") or info["versions"].get("torch") or ""
            if torch_backend.startswith("cu"):
                if not torch_cuda:
                    problems.append(
                        f"torch: установлена CPU-сборка ({torch_ver_full}), "
                        f"для ускорения на NVIDIA GPU требуется {torch_backend}"
                    )
                elif explicit_backend and f"+{torch_backend}" not in torch_ver_full:
                    problems.append(
                        f"torch: установлена сборка {torch_ver_full}, запрошена {torch_backend}"
                    )
            elif torch_backend == "cpu" and explicit_backend and torch_cuda:
                problems.append(
                    f"torch: установлена CUDA-сборка ({torch_ver_full}), запрошена cpu"
                )
        return problems
    except (ValueError, KeyError, IndexError, TypeError):
        return ["не удалось проверить версии в выбранном окружении"]


def _setup_profile(
    settings: Settings,
    profile: str,
    *,
    venv_arg: Optional[str] = None,
    python_arg: Optional[str] = None,
    cuda_arg: Optional[str] = None,
    install: bool = False,
    dry_run: bool = False,
    auto_repair_existing: bool = False,
) -> int:
    generator = profile == "generator"
    stage = DOCTOR_STAGE[profile]
    venv_dir = settings.resolve(venv_arg) if venv_arg else settings.venv_dir(generator)
    python = venv_python(venv_dir)
    reqs = settings.root / "requirements" / f"{profile}.txt"

    print(f"Профиль зависимостей: {profile}")
    print(f"Корень репозитория:  {settings.root}")
    print(f"Каталог venv:        {venv_dir}")
    print(f"Файл зависимостей:   {reqs}")

    state = _venv_state(venv_dir)
    need_create = state in ("missing", "empty")

    if state in _STATE_HINTS:
        raise PipelineError(_STATE_HINTS[state].format(venv=venv_dir, python=python))

    _ensure_requirements(reqs)
    entries = _parse_pinned_requirements(reqs)
    torch_pkgs = _pinned_torch_packages(entries)
    torch_backend, explicit_backend = _resolve_torch_backend(
        cuda_arg, settings, has_torch=bool(torch_pkgs)
    )
    need_backend_step = bool(
        torch_pkgs
        and torch_backend
        and (torch_backend.startswith("cu") or (torch_backend == "cpu" and explicit_backend))
    )
    extra_index = f"{PYTORCH_WHL_BASE}/{torch_backend}" if need_backend_step else None

    if state == "venv" and not install:
        problems = _compatibility(
            python,
            reqs,
            profile,
            torch_backend=torch_backend,
            explicit_backend=explicit_backend,
        )
        if problems:
            if auto_repair_existing:
                print(
                    f"Существующее окружение {venv_dir} требует доустановки "
                    f"({'; '.join(problems)}) — обновляю профиль {profile}..."
                )
                install = True
            else:
                raise PipelineError(
                    "Окружение несовместимо: " + "; ".join(problems)
                    + f". Выберите другой VENV_PATH или setup --profile {profile} --install."
                )
        else:
            print("Совместимое окружение уже настроено — переиспользуем, ничего не меняем.")
            print(f"Обновить зависимости: python scripts/00_setup.py --profile {profile} --install")
            return 0

    update_existing = state == "venv" and install
    base_python = _resolve_base_python(python_arg, profile=profile) if need_create else None

    if dry_run:
        print("[dry-run] План действий (ничего не выполнено):")
        step = 1
        if need_create:
            print(f"  {step}. {_format_cmd([str(base_python), '-m', 'venv', str(venv_dir)])}")
            step += 1
        if need_backend_step and torch_backend:
            print(f"  {step}. {_format_cmd(_torch_backend_cmd(python, torch_pkgs, torch_backend))}")
            step += 1
        install_cmd = [str(python), "-m", "pip", "install", "-r", str(reqs)]
        if extra_index:
            install_cmd.extend(["--extra-index-url", extra_index])
        if update_existing:
            install_cmd.append("--upgrade")
        print(f"  {step}. {_format_cmd(install_cmd)}")
        print("[dry-run] Готово. Запустите без --dry-run, чтобы применить.")
        return 0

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
    if need_backend_step and torch_backend:
        _pip_install_torch_backend(python, torch_pkgs, torch_backend)
    _pip_install(python, reqs, upgrade=update_existing, extra_index_url=extra_index)
    if profile in ("train", "export"):
        from .native import ensure_alignment
        ensure_alignment(python, settings.path("CACHE_DIR", "cache"), offline=settings.boolean("OFFLINE", False))
    print(f"Готово. Дальше: python scripts/01_doctor.py --stage {stage}")
    return 0


def _ensure_env_file(settings: Settings, *, dry_run: bool) -> Settings:
    env_path = settings.root / ".env"
    example_path = settings.root / ".env.example"
    if not env_path.is_file() and example_path.is_file():
        if dry_run:
            print(f"[dry-run] Скопирую {example_path} -> {env_path}")
        else:
            shutil.copy2(example_path, env_path)
            print(f"Создан файл настроек: {env_path} (из .env.example)")
        return Settings()
    return settings


def _run_all(args, settings: Settings) -> int:
    settings = _ensure_env_file(settings, dry_run=args.dry_run)
    free_gb = shutil.disk_usage(settings.root).free / (1024 ** 3)
    if free_gb < 26.0:
        print(
            f"Внимание: на диске свободно {free_gb:.1f} ГБ; для полной установки двух CUDA-окружений "
            "и моделей требуется ~25–27 ГБ (с учётом чекпоинтов обучения — ~35–40 ГБ).",
            file=sys.stderr,
        )
    for profile in ("train", "generator"):
        print(f"\n=== Настройка окружения: {profile} ===")
        _setup_profile(
            settings,
            profile,
            venv_arg=args.venv if profile == "train" else None,
            python_arg=args.python,
            cuda_arg=args.cuda,
            install=args.install,
            dry_run=args.dry_run,
            auto_repair_existing=True,
        )
    print("\n=== Загрузка базовых моделей ===")
    from . import models
    model_argv = ["--for", "all"]
    if args.base:
        model_argv.extend(["--base", args.base])
    if args.dry_run:
        model_argv.append("--dry-run")
    rc = models.main(model_argv)
    if rc != 0:
        return rc
    if not args.dry_run:
        print("\n=== Проверка готовности (doctor) ===")
        from . import doctor
        doctor.main(["--stage", "train"])
        doctor.main(["--stage", "generate"])
    print("\nУстановка завершена. Положите референс голоса в voices/my_voice/references/ и запустите:")
    print("  python scripts/03_prepare_dataset.py --voice my_voice")
    return 0


def main(argv: Optional[list] = None) -> int:
    """Точка входа setup; ошибки отдаёт через PipelineError (ловит common.run_cli)."""
    args = _build_parser().parse_args(argv)
    settings = Settings()
    if args.all:
        return _run_all(args, settings)
    return _setup_profile(
        settings,
        args.profile,
        venv_arg=args.venv,
        python_arg=args.python,
        cuda_arg=args.cuda,
        install=args.install,
        dry_run=args.dry_run,
    )
