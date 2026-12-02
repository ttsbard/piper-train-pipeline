# Конфигурация пайплайна (`.env` и пути)

Основной быстрый старт: [README](../../README.md#русский) · Установка окружения: [Установка окружения](environment-setup.md)

Настройки задаются в файле `.env` (создаётся копированием `.env.example`). Все относительные пути вычисляются от корня репозитория независимо от текущей рабочей папки терминала.

## Пути к виртуальным окружениям

```dotenv
VENV_PATH=./.venv
GENERATOR_VENV_PATH=./.venv-generator
```

- Скрипты из `scripts/` сами перезапускают выполнение в нужном интерпретаторе Python (`VENV_PATH` для валидации, обучения, продолжения, экспорта и синтеза; `GENERATOR_VENV_PATH` для генерации датасета в `03_prepare_dataset.py`). Ручная активация `venv` не нужна.
- Окружения можно хранить на другом диске (например, `E:/ModelHub/envs/piper-py311`).
- Если указанной папки ещё нет, `00_setup.py` создаст её; если совместимый `venv` уже существует — переиспользует без переустановки пакетов (обновление выполняется только с явным `--install`); непустая папка без `pyvenv.cfg` никогда не перезаписывается.

## Каталоги данных и готовые веса моделей

```dotenv
VOICES_DIR=./voices
DATASETS_DIR=./datasets
MODELS_DIR=./models
CACHE_DIR=./cache
RUNS_DIR=./runs
EXPORTS_DIR=./exports
TIMING_DIR=./logs/timing

GENERATOR_MODEL_PATH=
PIPER_BASE_CHECKPOINT=
PIPER_BASE_CONFIG=
AUTO_DOWNLOAD_MODELS=true
OFFLINE=false
FFMPEG_PATH=
```

- **Рабочие каталоги** (`MODELS_DIR`, `DATASETS_DIR`, `RUNS_DIR`, `EXPORTS_DIR` и др.) можно вынести на вместительный внешний диск.
- **Пути к весам:** если `GENERATOR_MODEL_PATH`, `PIPER_BASE_CHECKPOINT` и `PIPER_BASE_CONFIG` оставлены пустыми, пайплайн ищет закреплённые версии в `MODELS_DIR` (и скачивает недостающие при `AUTO_DOWNLOAD_MODELS=true` и `OFFLINE=false`). Если же путь задан явно, но файл отсутствует, выполнение сразу останавливается с понятной ошибкой без подмены другой моделью.
- **`FFMPEG_PATH`:** полный путь к исполняемому файлу `ffmpeg.exe` / `ffmpeg` (нужен только для `02_convert_reference.py`). Если пусто, `ffmpeg` ищется в системном `PATH`.
