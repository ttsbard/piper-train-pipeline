# Piper Voice Trainer

Turn a short voice sample into a fast, offline Piper `.onnx` model.
Обучение локальной голосовой модели Piper `.onnx` по короткому образцу речи.

**[English](#english) | [На русском](#русский)**

<a id="english"></a>

## English

**Piper Voice Trainer** is an end-to-end local pipeline for creating custom single-speaker [Piper](https://github.com/OHF-Voice/piper1-gpl) TTS voices from a short (`10–30 s`) reference recording.

Instead of recording 30+ minutes of studio audio manually, the pipeline uses [VoxCPM2](https://github.com/OpenBMB/VoxCPM) locally to synthesize a clean training dataset in your target voice, fine-tunes a base Piper VITS checkpoint with live TensorBoard monitoring, and exports a verified `.onnx` + `.onnx.json` bundle ready for [TTSBard](https://github.com/ttsbard/TTSBard), Piper CLI, or `sherpa-onnx`.

[Environment setup](docs/en/environment-setup.md) · [Dataset & voice profiles](docs/en/dataset-preparation.md) · [Export & sound tuning](docs/en/export-and-tuning.md) · [All docs](docs/en/README.md)

> [!WARNING]
> **Out of the box, only Russian (`ru`) is supported.** Following the quick start as-is will train a Russian voice. For English or any other language you **must** replace the text corpus, the base Piper checkpoint, and the `espeak_voice` setting first — otherwise training will not produce a usable voice. CLI status messages are also printed in Russian (all flags support `--help`).

<details>
<summary><b>How to adapt the pipeline to another language</b></summary>

The bundled presets use `ru_RU-irina-medium` / `ruslan` / `dmitri` and the 351-phrase corpus in `resources/corpora/ru/`. Treat them as a working example and reconfigure:

1. **Replace the text corpus:** provide a phrase list in your target language and point `"corpus"` in `voices/<my_voice>/voice.yaml` to it (and update `resources/corpora/ru/eval.txt` or pass `--text-file` during synthesis).
2. **Swap the base Piper checkpoint:** download a `.ckpt` + `config.json` for your language from [rhasspy/piper-checkpoints](https://huggingface.co/datasets/rhasspy/piper-checkpoints) and set `PIPER_BASE_CHECKPOINT` and `PIPER_BASE_CONFIG` in `.env` (VoxCPM2 itself supports multiple languages).
3. **Update language settings:** change `"language"` in `voices/<my_voice>/voice.yaml` and `"espeak_voice"` in `configs/experiments/default.yaml` (currently `"ru"`).

</details>

### Before you start

1. **Install Python 3.11 or 3.12:** on Windows, download from [python.org](https://www.python.org/downloads/) and **check "Add Python to PATH"** during installation. You never need to activate virtual environments manually — every script in `scripts/` automatically runs inside the configured `.venv` or `.venv-generator`.
2. **Install a C/C++ compiler** (required once during setup to compile Piper's `monotonic_align` extension):
   - **Windows:** [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with **Desktop development with C++**.
   - **Linux / WSL:** `sudo apt-get install python3-venv build-essential`.
3. **GPU & disk space:** an NVIDIA GPU with CUDA is strongly recommended, plus **~35–40 GB of free disk space** (~5.4 GB for the base Piper checkpoint and VoxCPM2 weights, ~20 GB for the two CUDA PyTorch environments, and ~6–13 GB for training checkpoints per voice). On Windows, `00_setup.py` automatically detects your NVIDIA driver via `nvidia-smi` and installs the matching CUDA PyTorch build (`--cuda auto` by default) — see [Environment setup](docs/en/environment-setup.md#gpu-and-cuda).
4. **FFmpeg (optional):** only needed if your reference clip is `.mp3` / `.m4a` / `.ogg` instead of `.wav`.

### Quick start: from voice sample to `.onnx`

Open PowerShell (or Bash) in the repository folder and run the commands below.

#### 1. Set up environments and download models (once)

**Fastest way (one command):** copies `.env.example` to `.env`, creates `.venv` and `.venv-generator`, downloads both models, and runs a readiness check:

```powershell
python scripts/00_setup.py --all
# If another Python (e.g. 3.13) is default on Windows, pass Python 3.11/3.12 explicitly:
# py -3.11 scripts/00_setup.py --all
# python scripts/00_setup.py --all --python "C:\Path\To\Python311\python.exe"
```

Or run each step manually if you want full control:

```powershell
Copy-Item .env.example .env          # Linux/macOS: cp .env.example .env
python scripts/00_setup.py --profile train
python scripts/00_setup.py --profile generator
python scripts/01_doctor.py --stage train
python scripts/02_download_models.py --for train
python scripts/02_download_models.py --for generate
```

#### 2. Add your reference audio and transcript

Put a clean `10–30 s` single-speaker recording (no background music, noise, or echo) and its **exact** UTF-8 text transcript into `voices/my_voice/references/` (`my_voice` is just an example — you can use any Latin folder name, e.g. `voices/anna/references/`, with `voice.yaml` inside):

```text
voices/my_voice/
├── voice.yaml
└── references/
    ├── ref_01.wav
    └── ref_01.txt
```

If you want to convert an MP3 manually beforehand (requires `ffmpeg` in `PATH` or `FFMPEG_PATH=...` in `.env`; on Windows you can install it via `winget install Gyan.FFmpeg`):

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
# For a male voice, you can choose a male base checkpoint (default is irina, female):
# python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default --base ruslan   # or --base dmitri
```

The terminal prints your **exact `RUN` path**, the **TensorBoard URL** (e.g. `http://127.0.0.1:6006`), and the exact resume command. To pause with `Ctrl+C` and continue later:

```powershell
python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --checkpoint last
```

`MY_RUN` is a placeholder: replace it with the run folder name, e.g. `runs/my_voice/default/20261201T133438Z-1017dae9`. If you lost the terminal output, pick the newest folder in `runs/my_voice/default/` (names start with a UTC timestamp).

> [!TIP]
> **How to track training progress.** The `default` preset allows up to `max_epochs: 1000` and does **not** stop on its own early — you decide when the voice is good enough.
> - **Epochs:** open the TensorBoard URL from the terminal (usually http://127.0.0.1:6006) → **Scalars**. The `epoch` value is your main progress indicator (out of `max_epochs`); the current step and epoch are also written to `runs/.../logs/train.log`.
> - **`val_loss`:** should go down and then flatten out. Once it has stopped improving noticeably, you can stop with `Ctrl+C`.
> - **Checkpoints:** `runs/.../checkpoints/best-*.ckpt` is kept for the lowest `val_loss` (top 3), plus periodic saves every 100 steps in `checkpoints/periodic/`.
> - **Audio tab:** TensorBoard periodically logs synthesized samples — listen to them to hear the voice improving without exporting.
> - **Quality check:** export `--checkpoint best` and listen — the final judgement is always by ear. If not satisfied, resume training with `06_resume.py`.
>
> Closed the browser tab? The URL is saved in `runs/.../tensorboard.json`. More details: [Training & TensorBoard](docs/en/training.md).

#### 5. Export to `.onnx` and test your voice

```powershell
python scripts/07_export.py --run runs/my_voice/default/MY_RUN --checkpoint best --format onnx
python scripts/08_synthesize.py --export exports/my_voice/MY_EXPORT --text "Привет, проверяем обученный голос."
```

Your ready-to-use `model.onnx` and `model.onnx.json` (plus sample WAVs in `samples/`) are saved in `exports/my_voice/MY_EXPORT/` (`MY_EXPORT` is the folder name printed by `07_export.py`; the newest folder in `exports/my_voice/`). Copy both files together into TTSBard or Piper. If the voice speaks too fast or too slow, adjust `"length_scale"` in `model.onnx.json` — no retraining needed ([tuning guide](docs/en/export-and-tuning.md#tuning-speech-speed-and-expressiveness-onnxjson)).

If you are curious how much time each stage took, generate a time summary:

```powershell
python scripts/10_voice_report.py --voice my_voice   # or --all for all voices
```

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

1. **Установите Python 3.11 или 3.12:** на Windows скачайте с [python.org](https://www.python.org/downloads/) и при установке обязательно отметьте **«Add Python to PATH»**. Активировать виртуальные окружения вручную не нужно: все скрипты в `scripts/` сами запускаются через настроенный `.venv` или `.venv-generator`.
2. **Установите компилятор C/C++** (нужен один раз при установке для сборки расширения `monotonic_align` в Piper):
   - **Windows:** [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) с компонентом **Desktop development with C++** (Разработка классических приложений на C++).
   - **Linux / WSL:** `sudo apt-get install python3-venv build-essential`.
3. **Видеокарта и место на диске:** рекомендуется видеокарта NVIDIA с поддержкой CUDA и **~35–40 ГБ свободного места** (~5.4 ГБ под базовый чекпоинт Piper и веса VoxCPM2, ~20 ГБ под два CUDA PyTorch-окружения и ~6–13 ГБ под чекпоинты при обучении одного голоса). На Windows `00_setup.py` сам определяет драйвер NVIDIA через `nvidia-smi` и ставит подходящую CUDA-сборку PyTorch (`--cuda auto` по умолчанию) — см. [установку окружения](docs/ru/environment-setup.md#видеокарта-и-cuda).
4. **FFmpeg (необязательно):** нужен только если исходный образец записан в `.mp3` / `.m4a` / `.ogg`, а не в `.wav`.
5. **Язык обучения:** закреплённый базовый чекпоинт (`ru_RU-irina-medium`) и встроенный корпус на 351 фразу в `resources/corpora/ru/` рассчитаны на **русский язык (`ru`)**. Двуязычный режим RU+EN пока вынесен в [план исследований](docs/research/bilingual-training.md).

### Быстрый старт: от образца голоса до `.onnx`

Откройте PowerShell (или Bash) в папке репозитория и выполните команды ниже.

#### 1. Разверните окружения и скачайте модели (один раз)

**Самый простой способ (одной командой):** сам создаст `.env` из `.env.example`, развернёт `.venv` и `.venv-generator`, скачает обе модели и проверит готовность системы:

```powershell
python scripts/00_setup.py --all
# Если в системе по умолчанию другой Python (например, 3.13), укажите Python 3.11/3.12 явно:
# py -3.11 scripts/00_setup.py --all
# python scripts/00_setup.py --all --python "C:\Path\To\Python311\python.exe"
```

Либо выполните установку и загрузку по шагам (если хотите контролировать каждый этап):

```powershell
Copy-Item .env.example .env          # В Linux/macOS: cp .env.example .env
python scripts/00_setup.py --profile train
python scripts/00_setup.py --profile generator
python scripts/01_doctor.py --stage train
python scripts/02_download_models.py --for train
python scripts/02_download_models.py --for generate
```

#### 2. Положите образец голоса и точную расшифровку

Поместите чистую запись одного диктора (`10–30 сек` без музыки, шума и эха) и её **точную** расшифровку в кодировке UTF-8 в папку `voices/my_voice/references/` (`my_voice` — просто пример, можно задать любое латинское имя, например `voices/anna/references/`, вместе с файлом `voice.yaml`):

```text
voices/my_voice/
├── voice.yaml
└── references/
    ├── ref_01.wav
    └── ref_01.txt
```

Если хотите конвертировать MP3 заранее вручную (для этого нужен `ffmpeg` в `PATH` или путь `FFMPEG_PATH=...` в `.env`; на Windows можно поставить командой `winget install Gyan.FFmpeg`):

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
# Для мужского голоса можно выбрать мужской базовый чекпоинт (по умолчанию irina — женский):
# python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default --base ruslan   # или --base dmitri
```

В терминале появятся **точный путь `RUN`**, адрес **TensorBoard** (например, `http://127.0.0.1:6006`) и готовая команда для продолжения. Остановить обучение можно через `Ctrl+C`, а продолжить с последнего целого сохранения — командой:

```powershell
python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --checkpoint last
```

`MY_RUN` — заглушка: подставьте имя папки запуска, например `runs/my_voice/default/20261201T133438Z-1017dae9`. Если вывод терминала потерялся, возьмите самую свежую папку в `runs/my_voice/default/` (имена начинаются с отметки времени UTC).

> [!TIP]
> **Как следить за прогрессом обучения.** Пресет `default` разрешает до `max_epochs: 1000` и **сам рано не останавливается** — момент остановки выбираете вы.
> - **Эпохи:** откройте адрес TensorBoard из терминала (обычно http://127.0.0.1:6006) → вкладка **Scalars**. Значение `epoch` — главный индикатор прогресса (из `max_epochs`); текущие шаг и эпоха также пишутся в `runs/.../logs/train.log`.
> - **`val_loss`:** должен снижаться, а затем выйти на плато. Когда он перестал заметно улучшаться, обучение можно остановить через `Ctrl+C`.
> - **Чекпоинты:** в `runs/.../checkpoints/best-*.ckpt` хранятся 3 лучших по `val_loss`, плюс периодические сохранения каждые 100 шагов в `checkpoints/periodic/`.
> - **Вкладка Audio:** TensorBoard периодически сохраняет примеры синтеза — слушайте их, чтобы оценить прогресс голоса без экспорта.
> - **Проверка качества:** экспортируйте `--checkpoint best` и послушайте — итоговая оценка всегда на слух. Если не устраивает — продолжите обучение через `06_resume.py`.
>
> Закрыли вкладку? Адрес сохранён в `runs/.../tensorboard.json`. Подробнее: [Обучение и TensorBoard](docs/ru/training.md).

#### 5. Экспортируйте в `.onnx` и послушайте результат

```powershell
python scripts/07_export.py --run runs/my_voice/default/MY_RUN --checkpoint best --format onnx
python scripts/08_synthesize.py --export exports/my_voice/MY_EXPORT --text "Привет, проверяем обученный голос."
```

Готовые файлы `model.onnx` и `model.onnx.json` (а также контрольные записи в `samples/`) появятся в `exports/my_voice/MY_EXPORT/` (`MY_EXPORT` — имя папки, которое печатает `07_export.py`; это самая свежая папка в `exports/my_voice/`). Переносите оба файла вместе в TTSBard или Piper. Если голос звучит слишком быстро или медленно, подстройте `"length_scale"` прямо в `model.onnx.json` без переобучения — см. [инструкцию по настройке звучания](docs/ru/export-and-tuning.md#тонкая-настройка-голоса-после-экспорта-onnxjson).

Если интересно посмотреть, сколько времени занял каждый этап, можно собрать сводный отчёт:

```powershell
python scripts/10_voice_report.py --voice my_voice   # или --all по всем голосам
```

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
