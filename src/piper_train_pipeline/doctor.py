"""Doctor: проверка окружения «только чтение» — интерпретатор, зависимости, пути, GPU.

Ничего не изменяет на диске и не обращается в сеть: импортируемые модули
проверяются реальным импортом в выбранном интерпретаторе
в подпроцессе, GPU — через короткий скрипт ``torch`` (стадия train).

Коды выхода: 0 — всё готово; 1 — интерпретатор отсутствует или не запускается;
2 — не хватает зависимостей стадии.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Optional

from .settings import PATH_DEFAULTS, Settings

STAGES = ("core", "train", "generate", "export")

PROFILE_FOR_STAGE = {"core": "core", "train": "train", "generate": "generator", "export": "export"}

MODEL_KEYS = ("GENERATOR_MODEL_PATH", "PIPER_BASE_CHECKPOINT", "PIPER_BASE_CONFIG")

# Проверяются имена модулей (не пакетов pip). Списки соответствуют будущим
# requirements/<профиль>.txt и уточняются после фиксации версий на этапе P0;
# править только здесь.
IMPORT_CHECKS = {
    "core": ["yaml"],
    "train": ["yaml", "torch", "lightning", "tensorboard", "piper.train.vits.monotonic_align"],
    "generate": ["numpy", "torch", "torchaudio", "voxcpm", "scipy", "soundfile"],
    "export": ["onnx", "onnxruntime", "piper", "piper.train.vits.monotonic_align"],
}

EXIT_OK = 0
EXIT_NO_INTERPRETER = 1
EXIT_MISSING_IMPORTS = 2

_IMPORT_CHECK_CODE = (
    "import importlib, json, sys\n"
    "result = {}\n"
    "for name in json.loads(sys.argv[1]):\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "        result[name] = True\n"
    "    except Exception:\n"
    "        result[name] = False\n"
    "print(json.dumps(result))\n"
)

_TORCH_GPU_CODE = (
    "import json, torch\n"
    "info = {\n"
    "    'torch': torch.__version__,\n"
    "    'cuda_available': bool(torch.cuda.is_available()),\n"
    "    'device_count': int(torch.cuda.device_count()),\n"
    "}\n"
    "info['device_name'] = torch.cuda.get_device_name(0) if info['cuda_available'] else None\n"
    "print(json.dumps(info))\n"
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="01_doctor.py",
        description=(
            "Проверка окружения без изменений: выбранный интерпретатор, зависимости "
            "стадии, каталоги из .env, GPU (только чтение, без сети и установки пакетов)."
        ),
        epilog=(
            "Коды выхода: 0 — всё готово; 1 — интерпретатор отсутствует или не "
            "запускается; 2 — не хватает зависимостей стадии.\n\n"
            "Пример: python scripts/01_doctor.py --stage train"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="core",
        help="какая стадия проверяется: core/train/generate/export (по умолчанию: core)",
    )
    return parser


def _run_check(python: Path, script_args: list) -> "tuple[bool, str]":
    """Запустить подпроцесс выбранного интерпретатора; (успех, вывод/причина)."""
    try:
        proc = subprocess.run(
            [str(python), *script_args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"не удалось запустить: {error}"
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (lines[-1] if lines else f"код {proc.returncode}")
    return True, (proc.stdout or "").strip()


def _last_json(text: str):
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except ValueError:
        return None


def _check_interpreter(python: Path, stage: str) -> "tuple[bool, list]":
    """Проверить наличие и запуск интерпретатора; вернуть (работает, проблемы)."""
    if not python.is_file():
        print(f"[!] Интерпретатор не найден: {python}")
        print(f"    Настройте окружение: python scripts/00_setup.py --profile {PROFILE_FOR_STAGE[stage]}")
        return False, [f"Интерпретатор не найден: {python}"]
    ok, output = _run_check(python, ["-V"])
    if ok:
        print(f"[OK] Интерпретатор запускается: {output}")
        return True, []
    print(f"[!] Интерпретатор найден, но не запускается: {output}")
    print(f"    Пересоздайте venv или выберите другой путь: python scripts/00_setup.py --help")
    return False, [f"Интерпретатор не запускается: {output}"]


def _check_imports(python: Path, stage: str) -> "tuple[list, list]":
    """Проверить модули стадии; вернуть (список отсутствующих, проблемы)."""
    modules = IMPORT_CHECKS[stage]
    ok, output = _run_check(python, ["-c", _IMPORT_CHECK_CODE, json.dumps(modules)])
    status = _last_json(output) if ok else None
    if not isinstance(status, dict):
        message = f"проверка зависимостей не удалась: {output if not ok else 'неожиданный вывод'}"
        print(f"[!] {message.capitalize()}")
        return [], [message]
    missing = sorted(name for name, present in status.items() if not present)
    for name in sorted(status):
        mark = "OK" if status[name] else "!!"
        state = "есть" if status[name] else "отсутствует"
        print(f"[{mark}] Модуль {name}: {state}")
    if missing:
        print(f"    Установите недостающее: python scripts/00_setup.py --profile {PROFILE_FOR_STAGE[stage]} --install")
    return missing, []


def _report_gpu(python: Path, stage: str = "train") -> None:
    ok, output = _run_check(python, ["-c", _TORCH_GPU_CODE])
    info = _last_json(output) if ok else None
    if not isinstance(info, dict):
        print(f"[—] GPU: информацию получить не удалось ({output})")
        return
    if info.get("cuda_available"):
        print(
            f"[OK] GPU (torch): {info.get('device_name')} — устройств: "
            f"{info.get('device_count')}, torch {info.get('torch')}"
        )
    else:
        torch_ver = str(info.get("torch") or "")
        action = "генерация" if stage == "generate" else "обучение"
        print(f"[—] CUDA недоступна (torch {torch_ver}) — {action} пойдёт на CPU.")
        if "+cpu" in torch_ver:
            profile = PROFILE_FOR_STAGE.get(stage, "train")
            print(
                f"    Если в системе есть карта NVIDIA, обновите PyTorch с CUDA: "
                f"python scripts/00_setup.py --profile {profile} --install"
            )


def _report_paths(settings: Settings) -> None:
    print("Каталоги (значения из .env или встроенные значения по умолчанию):")
    for key, default in PATH_DEFAULTS.items():
        path_value = settings.path(key, default)
        exists = path_value is not None and path_value.exists()
        note = "" if exists else " (пока не существует)"
        print(f"  [{'OK' if exists else '--'}] {key}: {path_value}{note}")

    explicit = [key for key in MODEL_KEYS if settings.get(key)]
    if not explicit:
        print("Явные пути моделей не заданы: пустые значения — поиск/загрузка по реестру (стадия скачивания).")
        return
    print("Явные пути моделей:")
    for key in explicit:
        path_value = settings.path(key)
        exists = path_value is not None and path_value.exists()
        note = "" if exists else " — задан явно, но отсутствует; автоматически другой моделью не заменяется"
        print(f"  [{'OK' if exists else '!!'}] {key}: {path_value}{note}")


def main(argv: Optional[list] = None) -> int:
    """Точка входа doctor; возвращает код выхода (0/1/2)."""
    args = _build_parser().parse_args(argv)
    settings = Settings()
    stage = args.stage
    generator = stage == "generate"
    python = settings.python(generator=generator)

    print(f"=== Doctor: стадия {stage} ===")
    print(f"Корень репозитория: {settings.root}")
    if settings.env_file.is_file():
        print(f"Файл .env: найден ({settings.env_file})")
    else:
        print("Файл .env: не найден — используются значения по умолчанию")
    print(f"Интерпретатор venv: {python}")

    problems: list = []
    working, interpreter_problems = _check_interpreter(python, stage)
    problems.extend(interpreter_problems)
    exit_code = EXIT_OK if working else EXIT_NO_INTERPRETER

    if working:
        missing, import_problems = _check_imports(python, stage)
        problems.extend(import_problems)
        if import_problems:
            # сам интерпретатор/подпроцесс проверки не работает — это уровень «1»
            exit_code = max(exit_code, EXIT_NO_INTERPRETER)
        elif missing:
            exit_code = max(exit_code, EXIT_MISSING_IMPORTS)
        if stage in ("train", "generate") and "torch" not in missing:
            _report_gpu(python, stage)

    _report_paths(settings)

    if exit_code == EXIT_OK:
        print(f"Итог: окружение для стадии '{stage}' готово.")
    else:
        print(f"Итог: есть проблемы (код {exit_code}).")
        for item in problems:
            print(f"  - {item}")
    return exit_code
