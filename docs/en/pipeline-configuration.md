# Pipeline Configuration (`.env` and Paths)

Main quick start: [README](../../README.md#english) · Environment setup: [Environment setup](environment-setup.md)

All settings live in `.env` (copied from `.env.example`). Relative paths are always resolved from the repository root regardless of the current working directory.

## Virtual environment paths

```dotenv
VENV_PATH=./.venv
GENERATOR_VENV_PATH=./.venv-generator
```

- Every stage in `scripts/` automatically re-launches itself inside the configured Python interpreter (`VENV_PATH` for validation, training, resume, export, and synthesis; `GENERATOR_VENV_PATH` for `03_prepare_dataset.py` generation). Manual venv activation is never required.
- You can point `VENV_PATH` and `GENERATOR_VENV_PATH` to shared environments on another drive (e.g. `E:/ModelHub/envs/piper-py311`).
- If the target directory does not exist, `00_setup.py` creates it; if a compatible venv already exists there, it is reused without reinstalling packages unless `--install` is passed; a non-empty folder that is not a Python venv is never overwritten.

## Storage directories and pre-downloaded weights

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

- **Storage roots** (`MODELS_DIR`, `DATASETS_DIR`, `RUNS_DIR`, `EXPORTS_DIR`, etc.) can be moved to a larger SSD/HDD outside the repository.
- **Model paths:** when `GENERATOR_MODEL_PATH`, `PIPER_BASE_CHECKPOINT`, and `PIPER_BASE_CONFIG` are empty, the pipeline uses pinned artifacts inside `MODELS_DIR` (downloading them automatically when `AUTO_DOWNLOAD_MODELS=true` and `OFFLINE=false`). If an explicit file path is set in `.env` and does not exist on disk, the pipeline stops with a clear error rather than silently substituting another model.
- **`FFMPEG_PATH`:** full path to `ffmpeg.exe` / `ffmpeg` (used only by `02_convert_reference.py`). When empty, `ffmpeg` is searched in system `PATH`.
