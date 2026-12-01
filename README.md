# Piper: от референса до обученной ONNX-модели

Отдельные скрипты для подготовки датасета, генерации VoxCPM2 по референсу, обучения Piper с TensorBoard, продолжения из checkpoint и экспорта. Можно использовать несколько входных голосов и сохранять несколько моделей каждого голоса. Для начала используйте готовый русский датасет: **351 запись, около 24 минут, 22 050 Гц mono PCM16**.

## 1. Окружение и пути

Нужен Python 3.11 или 3.12. Для GPU — совместимая установка PyTorch/CUDA. Все команды выполняются из корня репозитория в PowerShell или Bash; активация venv не требуется.

```powershell
Copy-Item .env.example .env
python scripts/00_setup.py --profile train
python scripts/01_doctor.py --stage train
```

В Bash первая команда: `cp .env.example .env`. Setup создаёт `.venv/` и устанавливает зависимости. Для сборки Piper `monotonic_align` нужен C/C++ компилятор: Linux `build-essential`, Windows Visual Studio Build Tools с компонентом C++. Подробнее: [установка](docs/environment_setup.md).

Если окружения и веса уже есть, сначала укажите их в `.env`:

```dotenv
VENV_PATH=E:/ModelHub/envs/piper-py311
GENERATOR_VENV_PATH=E:/ModelHub/envs/voxcpm2-py312
PIPER_BASE_CHECKPOINT=E:/my-models/base.ckpt
PIPER_BASE_CONFIG=E:/my-models/config.json
GENERATOR_MODEL_PATH=E:/my-models/VoxCPM2
```

Можно задать любой каталог venv; если он отсутствует, setup развернёт его там. Существующее окружение проверяется и переиспользуется; установка/обновление пакетов в нём выполняется только явным `--install`. По умолчанию используются `.venv/` и отдельное `.venv-generator/`. Python, Piper и TensorBoard запускаются из выбранного окружения. Полный [контракт `.env` и путей](docs/pipeline_configuration.md).

Если пути к моделям пустые, загрузите закреплённые версии рядом с репозиторием:

```powershell
python scripts/02_download_models.py --for train
```

Они попадут в `models/piper/ru_RU-irina-medium/`. Источники, версии, размеры и SHA256 находятся в `configs/models.lock.json`. Явно заданный отсутствующий путь считается ошибкой. `OFFLINE=true` запрещает загрузки. Генератор для готового датасета не нужен.

Варианты Irina и свежие русские базы разобраны в [исследовании checkpoints](docs/checkpoint_research.md). `.ckpt` нужен для обучения, ONNX — для синтеза; это разные артефакты. Источник второго тренировочного варианта Irina уточняется, поэтому пока в загрузчике закреплён один подтверждённый `.ckpt`.

## 2. Сначала проверить на готовом датасете

```powershell
python scripts/03_prepare_dataset.py --source default
python scripts/04_validate_dataset.py --dataset default-ru-v1
python scripts/05_train.py --dataset default-ru-v1 --experiment smoke
```

`smoke` — несколько шагов для проверки всего процесса, а не качественная обученная модель. Для обычного обучения:

```powershell
python scripts/05_train.py --dataset default-ru-v1 --experiment default
```

В терминале появятся **точный путь RUN**, команда продолжения и **URL TensorBoard**. Например:

```text
runs/marina/default/20261201T120000Z-a1b2c3d4/
```

Датасет копируется из `resources/default-ru-v1/`; оригинал сохраняется. Проверка пишет статистику и сохранённые train/val/test ID. Логи, метрики, контрольное аудио и checkpoints находятся внутри выбранного run. Настройки: `configs/experiments/default.yaml`; для изменения эксперимента скопируйте этот файл под новым именем. Параметры `--batch-size`, `--max-steps`, `--max-epochs`, `--device` переопределяют соответствующие значения.

## 3. Продолжить обучение

Подставьте путь, напечатанный вашим запуском:

```powershell
python scripts/06_resume.py --run runs/marina/default/MY_RUN --checkpoint last
```

Восстанавливаются веса, оптимизаторы, scheduler и счётчики trainer. `last` выбирается только среди целых checkpoints этого run, с проверкой SHA256. При изменении данных, разделения или сохранённого конфига продолжение блокируется. Новый fine-tune от базовых весов начинается отдельным `05_train.py` со счётчиками с нуля.

Чтобы продлить завершённый smoke-прогон, задайте **общий новый предел**, например `--max-steps 8`. Для выбора конкретного файла: `--checkpoint checkpoints/periodic/step-000000004.ckpt`. Имена фактических файлов смотрите в каталоге run.

TensorBoard остаётся доступен после завершения обучения. Его можно остановить:

```powershell
python scripts/06_resume.py --run runs/marina/default/MY_RUN --stop-dashboard
```

Подробности: [обучение](docs/training.md), [восстановление](docs/resume.md).

## 4. Экспортировать и послушать

```powershell
python scripts/07_export.py --run runs/marina/default/MY_RUN --checkpoint best --format onnx
python scripts/08_synthesize.py --export exports/marina/MY_EXPORT --text "Привет, проверяем обученный голос."
```

Путь экспорта печатается в терминале. Если validation ещё не сохранила `best`, укажите `--checkpoint last`. Экспорт проверяет ONNX, загружает модель через runtime и сохраняет контрольные WAV. Публикация в конечную папку происходит после успешных проверок. Каждый экспорт имеет собственный каталог и manifest; прежний результат не перезаписывается.

Дополнительный пакет sherpa-onnx:

```powershell
python scripts/07_export.py --run runs/marina/default/MY_RUN --checkpoint best --format sherpa
```

Файлы и ограничения runtime описаны в [инструкции экспорта](docs/export.md).

## 5. Подготовить свой голос

**Для уже настроенного my_voice — одна команда по полному дефолтному корпусу из 351 фразы:**

```powershell
python scripts/03_prepare_dataset.py --source generate --voice my_voice
```

Выходная папка выбирается автоматически: `datasets/my_voice-ru-v1/`. Указывать `--dataset` необязательно; этот аргумент нужен только для другого имени результата. Повтор той же команды продолжает незавершённую генерацию с теми же входами.

Создайте `voices/alice/voice.yaml` по примеру `configs/voices/example.yaml`. Положите референсы и точные тексты записей:

```text
voices/alice/
├── voice.yaml
└── references/
    ├── ref_01.wav
    ├── ref_01.txt
    ├── ref_02.wav
    └── ref_02.txt
```

В профиле укажите `voice_id: alice`. Несколько референсов в одном профиле должны принадлежать одному голосу. `first` использует первый референс, `round_robin` чередует их между фразами. Разные люди — разные профили, например `alice` и `bob`.

Если исходник MP3, сначала конвертируйте отдельным скриптом:

```powershell
python scripts/02_convert_reference.py --input voices/my_voice/references/my_voice.mp3
```

Путь к FFmpeg задаётся в `.env`: `FFMPEG_PATH=C:/tools/ffmpeg/bin/ffmpeg.exe`. Если пусто, скрипт ищет его в `PATH`. Рядом появится WAV mono PCM16 24 кГц; MP3 сохранится. Для замены существующего WAV нужен `--force`, другой путь задаётся через `--output`. Скрипт использует стандартную библиотеку Python и не требует venv. WAV и соответствующий TXT укажите в `voice.yaml`; профиль автоматически не меняется. Для уже готового WAV или обучения на готовом датасете FFmpeg этому pipeline не требуется.

```powershell
python scripts/00_setup.py --profile generator
python scripts/02_download_models.py --for generate
python scripts/03_prepare_dataset.py --source generate --voice alice --dataset alice-ru-v1
python scripts/04_validate_dataset.py --dataset alice-ru-v1
python scripts/05_train.py --voice alice --dataset alice-ru-v1 --experiment default
```

Корпус задаётся в профиле. Корпус по умолчанию содержит 351 уникальную фразу из стартового набора. Короткий пример из 20 фраз сохранён отдельно в `resources/texts/demo.txt`. Для серьёзного обучения корпус можно дополнительно расширить. Повтор генерации продолжает недостающие записи; изменение референсов или настроек требует нового dataset ID. [Подготовка данных](docs/dataset_preparation.md).

### Как выбрать нужный голос при генерации

Общий русский корпус: `resources/corpora/ru/train.txt` (351 фраза), контрольные тексты — `resources/corpora/ru/eval.txt`. Он подходит для разных голосов; новый пример профиля уже ссылается на него. Старый путь `resources/texts/train.txt` сохранён для текущих запусков. Подробнее: [корпуса](resources/corpora/README.md).

RU+EN в одной модели требует обработки языка каждой строки при обучении и синтезе. Сейчас обучение использует один `espeak_voice: ru`; двуязычный режим ещё не реализован. [План RU+EN](docs/bilingual_training.md).

Передайте `--voice` с именем папки внутри `voices/` (либо настроенного `VOICES_DIR`). Например, для подготовленного профиля `my_voice`:

```powershell
python scripts/03_prepare_dataset.py --source generate --voice my_voice --dataset my_voice-ru-v1
```

| Аргумент | Что выбирает |
| --- | --- |
| `--source generate` | Генерацию записей по референсу |
| `--voice my_voice` | Профиль `voices/my_voice/voice.yaml` |
| `--dataset my_voice-ru-v1` | Выходной каталог `datasets/my_voice-ru-v1/` |

Конкретные WAV и TXT берутся из списка `references` выбранного профиля; пути в этом списке считаются от каталога голоса. Поле `voice_id` должно соответствовать этому голосу. Имя MP3/WAV в `--voice` передавать не нужно. Стратегия `first` использует первый референс, `round_robin` чередует несколько референсов одного человека между фразами. Автоматического выбора лучшей записи нет.

Ручная активация venv для `scripts/` не требуется: генерация сама запускается Python из `GENERATOR_VENV_PATH` в `.env`, обучение и экспорт — из `VENV_PATH`. Команды выше запускаются из корня репозитория.

Готовый внешний набор `metadata.csv` + `wavs/` можно импортировать:

```powershell
python scripts/03_prepare_dataset.py --source import --input E:/my-dataset --voice alice --dataset alice-import-v1
python scripts/04_validate_dataset.py --dataset alice-import-v1
```

Несколько голосов последовательно на одной GPU:

```powershell
python scripts/09_batch.py --voices alice,bob --experiment default --jobs 1
```

## Структура

Время новых запусков автоматически записывается по голосу. Чтобы узнать суммарные затраты на генерацию, обучение с продолжениями и экспорт:

```powershell
python scripts/10_voice_report.py --voice my_voice
```

`--all` показывает все записанные голоса, `--format json` выдаёт данные для анализа. Паузы между запусками в активное время не входят. Для уже работающего до обновления процесса точное время задним числом не появится. Подробности и расположение логов — [учёт времени](docs/time_tracking.md).

| Каталог | Содержимое |
| --- | --- |
| `scripts/` | Нумерованные точки входа, у каждой есть `--help` |
| `src/piper_train_pipeline/` | Общие настройки и реализация стадий |
| `.venv/`, `.venv-generator/` | Локальные окружения либо внешние пути из `.env` |
| `configs/` | Профили голосов, эксперименты, реестр моделей |
| `voices/` | Профили и личные референсы |
| `resources/` | Готовый стартовый датасет и корпуса текстов |
| `datasets/` | Подготовленные версии данных, QC и splits |
| `models/`, `cache/` | Скачанные веса и промежуточные данные |
| `runs/<voice>/<experiment>/<run>/` | Конфиг, состояние, логи и checkpoints |
| `exports/<voice>/<export>/` | Проверенные модели и контрольное аудио |
| `docs/` | Подробные инструкции |
| `.work/roadmaps/` | Утверждённый план и статус реализации |

`.env`, личные референсы, окружения и результаты исключены из Git. Старые `remote_setup/`, `docs/run_train*`, `start_tts.sh` и конвертер в `sherpa/` оставлены для совместимости; основной процесс использует `scripts/`.

## Проверки и источники

```powershell
python -m pip install -r requirements/dev.txt
python -m pytest tests -q
python scripts/05_train.py --dataset default-ru-v1 --experiment smoke --dry-run
```

Версии и установка: [окружение](docs/environment_setup.md). Piper API сверяется с [официальной инструкцией](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md); генератор — [VoxCPM](https://github.com/OpenBMB/VoxCPM).

У Piper 1.6.0 лицензия GPL-3.0-or-later; условия моделей и данных учитываются отдельно. Происхождение стартового набора описано в [его README](resources/default-ru-v1/README.md). Публичная публикация данных или моделей этим локальным процессом не выполняется.
