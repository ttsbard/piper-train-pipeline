# Piper Voice Trainer

Turn a short voice sample into a fast, offline Piper `.onnx` model.
Обучение локальной голосовой модели Piper `.onnx` по короткому образцу речи.

**[English](#english) | [На русском](#русский)**

<a id="english"></a>

## English

**Piper Voice Trainer** is an end-to-end local pipeline for creating custom single-speaker [Piper](https://github.com/OHF-Voice/piper1-gpl) TTS voices from a short (`10–30 s`) reference recording.

Instead of recording 30+ minutes of studio audio manually, the pipeline uses [VoxCPM2](https://github.com/OpenBMB/VoxCPM) locally to synthesize a clean training dataset in your target voice, fine-tunes a base Piper VITS checkpoint with live TensorBoard monitoring, and exports a verified `.onnx` + `.onnx.json` bundle ready for [TTSBard](https://github.com/ttsbard/TTSBard), Piper CLI, or `sherpa-onnx`.

[Environment setup](docs/en/environment-setup.md) · [Dataset & voice profiles](docs/en/dataset-preparation.md) · [Export & sound tuning](docs/en/export-and-tuning.md) · [All docs](docs/en/README.md)

### Before you start

- **OS & Python:** Windows 10/11 or Linux/WSL, **Python 3.11 or 3.12**. You never need to activate virtual environments manually — every script in `scripts/` automatically runs inside the configured `.venv` or `.venv-generator`.
- **C/C++ compiler:** required once during setup to compile Piper's `monotonic_align` extension:
  - **Windows:** *Visual Studio Build Tools* with **Desktop development with C++**.
  - **Linux / WSL:** `sudo apt-get install python3-venv build-essential`.
- **GPU & disk space:** an NVIDIA GPU with CUDA is strongly recommended (~6 GB of disk space for the base Piper checkpoint and VoxCPM2 weights). If `pip` installs a CPU-only PyTorch build, install a CUDA build matching your driver — see [Environment setup](docs/en/environment-setup.md#gpu-and-cuda).
- **FFmpeg (optional):** only needed if you convert `.mp3` / `.m4a` reference clips with `02_convert_reference.py`. Ready `.wav` clips do not require FFmpeg.
- **Language note:** the pinned base checkpoint (`ru_RU-irina-medium`) and bundled 351-sentence corpus in `resources/corpora/ru/` target **Russian (`ru`)**. CLI status messages are currently printed in Russian; all flags support `--help`.

### Quick start: train your own voice in 5 steps

Run all commands from the repository root in PowerShell or Bash.

#### 1. Set up environments and download models

```powershell
Copy-Item .env.example .env          # Linux/macOS: cp .env.example .env
python scripts/00_setup.py --profile train
python scripts/00_setup.py --profile generator
python scripts/01_doctor.py --stage train
python scripts/02_download_models.py --for train
python scripts/02_download_models.py --for generate
```

#### 2. Add your reference audio and transcript

Put a clean `10–30 s` single-speaker recording (no background music, noise, or echo) and its **exact** UTF-8 text transcript into `voices/my_voice/references/`:

```text
voices/my_voice/
├── voice.yaml
└── references/
    ├── ref_01.wav
    └── ref_01.txt
```

If your clip is an MP3 file, convert it to mono WAV first:

```powershell
python scripts/02_convert_reference.py --input voices/my_voice/references/sample.mp3 --output voices/my_voice/references/ref_01.wav
```

#### 3. Generate and validate the dataset

```powershell
python scripts/03_prepare_dataset.py --voice my_voice
python scripts/04_validate_dataset.py --dataset my_voice-ru-v1
```

This synthesizes 351 Russian phrases into `datasets/my_voice-ru-v1/` and locks train/val/test splits. If interrupted, re-running `03_prepare_dataset.py --voice my_voice` resumes from the remaining phrases. Listen to a few files in `datasets/my_voice-ru-v1/wavs/` before training.

#### 4. Train with TensorBoard

```powershell
python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default
```

The terminal prints your **exact `RUN` path**, the **TensorBoard URL** (e.g. `http://127.0.0.1:6006`), and the exact resume command. To pause with `Ctrl+C` and continue later:

```powershell
python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --checkpoint last
```

#### 5. Export to `.onnx` and test your voice

```powershell
python scripts/07_export.py --run runs/my_voice/default/MY_RUN --checkpoint best --format onnx
python scripts/08_synthesize.py --export exports/my_voice/MY_EXPORT --text "Привет, проверяем обученный голос."
```

Your ready-to-use `model.onnx` and `model.onnx.json` (plus sample WAVs in `samples/`) are saved in `exports/my_voice/MY_EXPORT/`. Copy both files together into TTSBard or Piper. If the voice speaks too fast or too slow, adjust `"length_scale"` in `model.onnx.json` — no retraining needed ([tuning guide](docs/en/export-and-tuning.md#tuning-speech-speed-and-expressiveness-onnxjson)).

### Useful workflows

| Task | How to run |
| --- | --- |
| **Quick pipeline smoke test** | Set `"corpus": "resources/corpora/ru/demo.txt"` (20 phrases) for a new test dataset and run `05_train.py ... --experiment smoke` (verifies setup in seconds; not a full voice model). When exporting a short smoke run without `best`, pass `--checkpoint last`. |
| **Import an existing WAV dataset** | `python scripts/03_prepare_dataset.py --source import --input E:/my-dataset --voice my_voice --dataset my_voice-import-v1` (then run `04_validate_dataset.py`; VoxCPM2 is not needed). |
| **Export for `sherpa-onnx` (1.x)** | `python scripts/07_export.py --run runs/my_voice/default/MY_RUN --checkpoint best --format sherpa` |
| **Train multiple voices in sequence** | `python scripts/09_batch.py --voices alice,bob --experiment default --jobs 1` |
| **Check total time spent on a voice** | `python scripts/10_voice_report.py --voice my_voice` (or `--all`) |
| **Stop background TensorBoard** | `python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --stop-dashboard` |
| **Store models/venvs on another drive** | Edit `VENV_PATH`, `GENERATOR_VENV_PATH`, `MODELS_DIR`, `DATASETS_DIR`, `RUNS_DIR`, or `PIPER_BASE_CHECKPOINT` in `.env` — see [Pipeline configuration](docs/en/pipeline-configuration.md). |

### Repository layout

| Path | Contents |
| --- | --- |
| `scripts/` | Numbered CLI entry points (`00_setup.py` … `10_voice_report.py`), each with `--help` |
| `src/piper_train_pipeline/` | Pipeline implementation, bootstrapper, validator, trainer, and exporter |
| `configs/` | Experiment presets (`default.yaml`, `smoke.yaml`), voice example, and `models.lock.json` |
| `voices/` | Voice profile template (`voices/my_voice/`); personal audio and extra voices are gitignored |
| `resources/corpora/ru/` | Shared Russian text corpora (`train.txt`, `demo.txt`, `eval.txt`) |
| `datasets/`, `runs/`, `exports/` | Generated datasets, training checkpoints/logs, and verified ONNX exports (gitignored) |
| `docs/` | Bilingual user guides (`docs/en/`, `docs/ru/`) and research notes (`docs/research/`) |

### Documentation

- [Environment setup](docs/en/environment-setup.md) · [Pipeline `.env` configuration](docs/en/pipeline-configuration.md)
- [Dataset preparation & voice profiles](docs/en/dataset-preparation.md)
- [Training & TensorBoard](docs/en/training.md) · [Checkpoints & resuming](docs/en/resume.md)
- [ONNX / sherpa-onnx export & sound tuning](docs/en/export-and-tuning.md)
- [Voice time tracking](docs/en/time-tracking.md) · [Documentation map](docs/README.md)
- [Research notes](docs/research/README.md) remain in Russian.

### License and ethics

This project is distributed under [GPL-3.0-only](LICENSE) (upstream Piper 1.6.0 is `GPL-3.0-or-later`). Downloaded third-party models and weights (such as VoxCPM2 and base Piper checkpoints) are governed by their respective upstream licenses. Always obtain explicit consent before cloning another person's voice.

---

<a id="русский"></a>

## Русский

**Piper Voice Trainer** — локальный конвейер для обучения собственных голосовых моделей [Piper](https://github.com/OHF-Voice/piper1-gpl) (`.onnx`) по короткому образцу речи (`10–30 секунд`).

Вместо ручной студийной записи получаса речи пайплайн локально генерирует чистый тренировочный датасет вашим тембром через [VoxCPM2](https://github.com/OpenBMB/VoxCPM), дообучает базовый чекпоинт Piper VITS с графиками в TensorBoard и экспортирует проверенную пару `.onnx` + `.onnx.json` для [TTSBard](https://github.com/ttsbard/TTSBard), Piper CLI или `sherpa-onnx`.

[Установка окружения](docs/ru/environment-setup.md) · [Профили голосов и датасеты](docs/ru/dataset-preparation.md) · [Экспорт и настройка темпа](docs/ru/export-and-tuning.md) · [Все инструкции](docs/ru/README.md)

### Перед началом

- **ОС и Python:** Windows 10/11 или Linux/WSL, **Python 3.11 или 3.12**. Активировать виртуальные окружения вручную не нужно: все скрипты в `scripts/` сами запускаются через настроенный `.venv` или `.venv-generator`.
- **Компилятор C/C++:** нужен один раз при установке для сборки расширения `monotonic_align` в Piper:
  - **Windows:** *Visual Studio Build Tools* с компонентом **Desktop development with C++** (Разработка классических приложений на C++).
  - **Linux / WSL:** `sudo apt-get install python3-venv build-essential`.
- **Видеокарта и место на диске:** рекомендуется видеокарта NVIDIA с поддержкой CUDA и около ~6 ГБ свободного места под базовый чекпоинт Piper и веса VoxCPM2. Если установилась CPU-версия PyTorch, поставьте сборку под вашу версию CUDA — см. [установку окружения](docs/ru/environment-setup.md#видеокарта-и-cuda).
- **FFmpeg (необязательно):** нужен только если исходный образец записан в `.mp3` / `.m4a` и вы конвертируете его через `02_convert_reference.py`. Для готовых `.wav` FFmpeg не требуется.
- **Язык обучения:** закреплённый базовый чекпоинт (`ru_RU-irina-medium`) и встроенный корпус на 351 фразу в `resources/corpora/ru/` рассчитаны на **русский язык (`ru`)**. Двуязычный режим RU+EN пока вынесен в [план исследований](docs/research/bilingual-training.md).

### Быстрый старт: свой голос за 5 шагов

Все команды выполняются из корня репозитория в PowerShell или Bash.

#### 1. Разверните окружения и скачайте модели

```powershell
Copy-Item .env.example .env          # В Linux/macOS: cp .env.example .env
python scripts/00_setup.py --profile train
python scripts/00_setup.py --profile generator
python scripts/01_doctor.py --stage train
python scripts/02_download_models.py --for train
python scripts/02_download_models.py --for generate
```

#### 2. Положите образец голоса и точную расшифровку

Поместите чистую запись одного диктора (`10–30 сек` без музыки, шума и эха) и её **точную** расшифровку в кодировке UTF-8 в папку `voices/my_voice/references/`:

```text
voices/my_voice/
├── voice.yaml
└── references/
    ├── ref_01.wav
    └── ref_01.txt
```

Если исходная запись в MP3, сначала конвертируйте её в mono WAV:

```powershell
python scripts/02_convert_reference.py --input voices/my_voice/references/sample.mp3 --output voices/my_voice/references/ref_01.wav
```

#### 3. Сгенерируйте и проверьте датасет

```powershell
python scripts/03_prepare_dataset.py --voice my_voice
python scripts/04_validate_dataset.py --dataset my_voice-ru-v1
```

В `datasets/my_voice-ru-v1/` появятся 351 озвученная фраза и фиксированное разбиение `train/val/test`. Если прервать генерацию, повторный запуск `03_prepare_dataset.py --voice my_voice` продолжит синтез с оставшихся фраз. Перед стартом тренировки выборочно послушайте несколько файлов в `datasets/my_voice-ru-v1/wavs/`.

#### 4. Запустите обучение с TensorBoard

```powershell
python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default
```

В терминале появятся **точный путь `RUN`**, адрес **TensorBoard** (например, `http://127.0.0.1:6006`) и готовая команда для продолжения. Остановить обучение можно через `Ctrl+C`, а продолжить с последнего целого сохранения — командой:

```powershell
python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --checkpoint last
```

#### 5. Экспортируйте в `.onnx` и послушайте результат

```powershell
python scripts/07_export.py --run runs/my_voice/default/MY_RUN --checkpoint best --format onnx
python scripts/08_synthesize.py --export exports/my_voice/MY_EXPORT --text "Привет, проверяем обученный голос."
```

Готовые файлы `model.onnx` и `model.onnx.json` (а также контрольные записи в `samples/`) появятся в `exports/my_voice/MY_EXPORT/`. Переносите оба файла вместе в TTSBard или Piper. Если голос звучит слишком быстро или медленно, подстройте `"length_scale"` прямо в `model.onnx.json` без переобучения — см. [инструкцию по настройке звучания](docs/ru/export-and-tuning.md#тонкая-настройка-голоса-после-экспорта-onnxjson).

### Частые сценарии

| Задача | Как запустить |
| --- | --- |
| **Быстрая техническая проверка** | Укажите `"corpus": "resources/corpora/ru/demo.txt"` (20 фраз) для тестового датасета и запустите `05_train.py ... --experiment smoke` (несколько шагов для проверки цепочки, не готовый голос). При экспорте короткого прогона без `best` передайте `--checkpoint last`. |
| **Импорт готового WAV-датасета** | `python scripts/03_prepare_dataset.py --source import --input E:/my-dataset --voice my_voice --dataset my_voice-import-v1` (затем `04_validate_dataset.py`; генератор VoxCPM2 не нужен). |
| **Пакет для `sherpa-onnx` (1.x)** | `python scripts/07_export.py --run runs/my_voice/default/MY_RUN --checkpoint best --format sherpa` |
| **Обучение нескольких голосов подряд** | `python scripts/09_batch.py --voices alice,bob --experiment default --jobs 1` |
| **Отчёт о затраченном времени** | `python scripts/10_voice_report.py --voice my_voice` (или `--all`) |
| **Остановка фонового TensorBoard** | `python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --stop-dashboard` |
| **Вынос моделей и `venv` на другой диск** | Укажите `VENV_PATH`, `GENERATOR_VENV_PATH`, `MODELS_DIR`, `DATASETS_DIR`, `RUNS_DIR` или `PIPER_BASE_CHECKPOINT` в `.env` — см. [конфигурацию пайплайна](docs/ru/pipeline-configuration.md). |

### Структура репозитория

| Путь | Назначение |
| --- | --- |
| `scripts/` | Нумерованные скрипты запуска (`00_setup.py` … `10_voice_report.py`), у каждого есть `--help` |
| `src/piper_train_pipeline/` | Реализация стадий подготовки, валидации, обучения и экспорта |
| `configs/` | Пресеты экспериментов (`default.yaml`, `smoke.yaml`), пример профиля и `models.lock.json` |
| `voices/` | Шаблон профиля (`voices/my_voice/`); личные референсы и другие голоса исключены из Git |
| `resources/corpora/ru/` | Общие русские текстовые корпуса (`train.txt`, `demo.txt`, `eval.txt`) |
| `datasets/`, `runs/`, `exports/` | Сгенерированные датасеты, запуски обучения и проверенные ONNX-модели (вне Git) |
| `docs/` | Двуязычные руководства (`docs/en/`, `docs/ru/`) и исследовательские заметки (`docs/research/`) |

### Документация

- [Установка окружения и моделей](docs/ru/environment-setup.md) · [Конфигурация `.env` и путей](docs/ru/pipeline-configuration.md)
- [Подготовка датасетов и профилей голоса](docs/ru/dataset-preparation.md)
- [Обучение и TensorBoard](docs/ru/training.md) · [Чекпоинты и продолжение обучения](docs/ru/resume.md)
- [Экспорт в ONNX / sherpa-onnx и подстройка звучания](docs/ru/export-and-tuning.md)
- [Учёт времени создания голоса](docs/ru/time-tracking.md) · [Карта документации](docs/README.md)
- [Исследования и планы развития](docs/research/README.md)

### Лицензия и этика

Код проекта распространяется по лицензии [GPL-3.0-only](LICENSE) (у upstream Piper 1.6.0 — `GPL-3.0-or-later`). На загружаемые сторонние модели и веса (VoxCPM2, базовые чекпоинты Piper) действуют условия их авторов. При клонировании чужого голоса обязательно получайте явное согласие владельца голоса.
