# Установка окружения и моделей

Основной быстрый старт: [README](../../README.md#русский) · Правила `.env` и путей: [Конфигурация пайплайна](pipeline-configuration.md)

## Профили окружений

Все команды запускаются из корня репозитория без ручной активации виртуального окружения:

```powershell
python scripts/00_setup.py --profile train
python scripts/00_setup.py --profile generator
python scripts/01_doctor.py --stage train
python scripts/01_doctor.py --stage generate
```

| Профиль | Каталог по умолчанию | Назначение |
| --- | --- | --- |
| `core` | `.venv/` | Чтение настроек, импорт готового датасета и валидация |
| `train` | `.venv/` | Piper 1.6.0, PyTorch, Lightning, TensorBoard, экспорт ONNX и синтез |
| `export` | `.venv/` | Экспорт чекпоинтов, проверка ONNX Runtime и контрольный синтез |
| `generator` | `.venv-generator/` | VoxCPM2 и генерация синтетического датасета по референсу |

Если у вас уже есть готовый записанный WAV-датасет для импорта, достаточно `--profile train` (устанавливать `generator` и качать VoxCPM2 не нужно). Если ранее создавался профиль `core`, доустановите пакеты обучения явно: `python scripts/00_setup.py --profile train --install`.

Существующие внешние окружения можно подключить через `VENV_PATH` и `GENERATOR_VENV_PATH` в `.env`: `00_setup.py` проверит совместимость и переиспользует их, не переустанавливая пакеты без флага `--install`.

## Python и системные инструменты сборки

Используйте **Python 3.11 или 3.12**. При создании окружения конкретный интерпретатор можно передать через `--python C:/Python311/python.exe` (или `--python python3.11`), а целевую папку — через `--venv <путь>` (не забудьте указать этот же путь в `.env`, чтобы его подхватили остальные скрипты).

Для обучения Piper VITS требуется сборка Cython-расширения `monotonic_align`:
- **Windows:** установите *Visual Studio Build Tools* с компонентом **Desktop development with C++** (Разработка классических приложений на C++).
- **Linux / WSL:** установите `python3-venv` и `build-essential` (`sudo apt-get install python3-venv build-essential`).

`00_setup.py` собирает недостающий `monotonic_align` из исходников Piper 1.6.0 (с проверкой SHA256) в локальном каталоге `cache/native/` и устанавливает его в выбранный `venv`.

Прямые зависимости закреплены в `requirements/` (Piper `1.6.0`, Lightning `2.6.5`, PyTorch `2.11.0`, VoxCPM `2.0.3`). Документация upstream: [обучение Piper](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md), [сборка monotonic_align](https://github.com/OHF-Voice/piper1-gpl/blob/main/build_monotonic_align.sh), [VoxCPM](https://github.com/OpenBMB/VoxCPM).

## Видеокарта и CUDA

Видеокарта NVIDIA существенно ускоряет и генерацию VoxCPM2, и обучение Piper:
- На Windows `00_setup.py` автоматически проверяет драйвер через `nvidia-smi` (`--cuda auto` / `TORCH_CUDA=auto`) и ставит подходящую CUDA-сборку PyTorch (`cu128` или `cu126`) из `download.pytorch.org/whl/` в `.venv` и `.venv-generator`.
- При необходимости сборку можно задать явно флагом `--cuda cu128` / `--cuda cu126` / `--cuda cpu` (или переменной `TORCH_CUDA=...` в `.env`). Если ранее в окружении стояла `+cpu` сборка, `python scripts/00_setup.py --profile train --install` (или `--all`) обновит её до CUDA.
- `01_doctor.py` проверяет `torch.cuda.is_available()` для стадий `train` и `generate` и выводит название GPU.
- `TRAIN_DEVICE=auto` (по умолчанию) выбирает доступную CUDA либо CPU; `--device cpu` удобен для быстрой отладки.
- Windows и WSL требуют отдельных каталогов виртуальных окружений; при этом веса моделей и датасеты на диске могут быть общими.

## Скачивание моделей и офлайн-режим

```powershell
python scripts/02_download_models.py --for train
python scripts/02_download_models.py --for generate
```

- `--for train` скачивает базовый русский чекпоинт Piper `.ckpt` и его JSON-конфиг (~846 МБ) в `models/piper/ru_RU-irina-medium/`.
- `--for generate` скачивает VoxCPM2 (~5 ГБ).
- Ревизии, размеры и контрольные суммы SHA256 зафиксированы в `configs/models.lock.json`. Проверенные файлы повторно не скачиваются.
- Если веса уже лежат локально, пропишите `PIPER_BASE_CHECKPOINT`, `PIPER_BASE_CONFIG` и `GENERATOR_MODEL_PATH` в `.env` — скачивание не потребуется.
- `OFFLINE=true` в `.env` полностью запрещает сетевые загрузки моделей. Помните, что для обучения нужен тренировочный PyTorch-файл `.ckpt`; готовая модель `.onnx` предназначена только для синтеза и не подходит для `PIPER_BASE_CHECKPOINT`.
