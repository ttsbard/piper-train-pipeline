# Environment Setup

Main quick start: [README](../../README.md#english) · `.env` and directory rules: [Pipeline configuration](pipeline-configuration.md)

## Setup profiles

All commands run from the repository root without manually activating a virtual environment:

```powershell
python scripts/00_setup.py --profile train
python scripts/00_setup.py --profile generator
python scripts/01_doctor.py --stage train
python scripts/01_doctor.py --stage generate
```

| Profile | Default directory | Purpose |
| --- | --- | --- |
| `core` | `.venv/` | Configuration loader, dataset preparation (`import`), and dataset validator |
| `train` | `.venv/` | Piper 1.6.0, PyTorch, Lightning, TensorBoard, ONNX export, and synthesis |
| `export` | `.venv/` | Checkpoint export, ONNX Runtime validation, and sample synthesis |
| `generator` | `.venv-generator/` | VoxCPM2 and synthetic voice dataset generation |

If you only import an already recorded WAV dataset, `--profile train` is enough (you do not need `generator` or VoxCPM2). If `core` was created earlier, upgrade it explicitly with `python scripts/00_setup.py --profile train --install`.

Existing external virtual environments can be configured via `VENV_PATH` and `GENERATOR_VENV_PATH` in `.env`; `00_setup.py` validates and reuses them without reinstalling packages unless `--install` is passed.

## Python and C/C++ build tools

Use **Python 3.11 or 3.12**. You can choose a specific interpreter when creating an environment via `--python C:/Python311/python.exe` (or `--python python3.11`) and a target folder via `--venv <path>` (also set that path in `.env` so subsequent stages use it).

Piper VITS requires compiling the Cython `monotonic_align` extension during setup:
- **Windows:** install *Visual Studio Build Tools* with the **Desktop development with C++** workload.
- **Linux / WSL:** install `python3-venv` and `build-essential` (e.g., `sudo apt-get install python3-venv build-essential`).

`00_setup.py` builds `monotonic_align` from verified Piper 1.6.0 sources (checked by SHA256) in `cache/native/` and installs it into the target virtual environment.

Direct dependency versions are pinned in `requirements/` (Piper `1.6.0`, Lightning `2.6.5`, PyTorch `2.11.0`, VoxCPM `2.0.3`). Upstream references: [Piper training](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md), [monotonic_align build](https://github.com/OHF-Voice/piper1-gpl/blob/main/build_monotonic_align.sh), [VoxCPM](https://github.com/OpenBMB/VoxCPM).

## GPU and CUDA

An NVIDIA GPU strongly accelerates both VoxCPM2 dataset generation and Piper training:
- On Windows, `00_setup.py` checks `nvidia-smi` automatically (`--cuda auto` / `TORCH_CUDA=auto`) and installs the matching CUDA PyTorch wheels (`cu128` or `cu126`) from `download.pytorch.org/whl/` into `.venv` and `.venv-generator`.
- You can override the PyTorch build explicitly via `--cuda cu128` / `--cuda cu126` / `--cuda cpu` (or `TORCH_CUDA=...` in `.env`). If an existing environment only has a `+cpu` build, `python scripts/00_setup.py --profile train --install` (or `--all`) upgrades it to CUDA.
- `01_doctor.py` checks `torch.cuda.is_available()` for both `train` and `generate` stages and prints the detected GPU name.
- `TRAIN_DEVICE=auto` (default) selects CUDA when available and falls back to CPU; `--device cpu` can be passed for debugging.
- Windows and WSL cannot share the same `.venv` directory; create separate virtual environments per OS (model weights and datasets on disk can still be shared).

## Downloading models and offline mode

```powershell
python scripts/02_download_models.py --for train
python scripts/02_download_models.py --for generate
```

- `--for train` downloads the base Russian Piper `.ckpt` and its JSON config (~846 MB) into `models/piper/ru_RU-irina-medium/`.
- `--for generate` downloads VoxCPM2 (~5 GB).
- Exact revisions, file sizes, and SHA256 checksums are locked in `configs/models.lock.json`. Already verified files are not re-downloaded.
- If you already have weights on disk, set `PIPER_BASE_CHECKPOINT`, `PIPER_BASE_CONFIG`, and `GENERATOR_MODEL_PATH` in `.env` — no downloads will run.
- Setting `OFFLINE=true` in `.env` blocks all network downloads. Note that Piper training requires a PyTorch `.ckpt` checkpoint; an exported `.onnx` model is for inference only and cannot be used as `PIPER_BASE_CHECKPOINT`.
