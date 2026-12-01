# loca_tts — Клонирование голоса через Piper TTS (VITS)

Локальное обучение, экспорт в ONNX и деплой легковесных TTS-моделей на Windows/Android.

Утверждён план единого процесса подготовки данных, обучения и экспорта: [roadmap](.work/roadmaps/2026-12-01-training-pipeline.md). Контракт настройки путей и Python-окружения описан в [docs/pipeline_configuration.md](docs/pipeline_configuration.md): существующий venv задаётся через `.env`, отсутствующий разворачивается setup, по умолчанию в `.venv/`. Эти скрипты пока запланированы; после реализации основной пошаговый гайд запуска будет в этом README.

## Структура проекта

```
.
├── docs/                          # Документация
│   ├── dataset_preparation.md     # Подготовка датасета (LJSpeech, Silero, M-AILABS, Whisper)
│   ├── environment_setup.md       # Настройка локального venv и генерация тестового датасета
│   └── presentation/              # Презентация гибридного подхода (PDF + Markdown)
├── learning/                      # Образовательные материалы
│   ├── learning.md                # Как устроен Piper/VITS, GAN-обучение, чекпоинты, экспорт ONNX
│   ├── raw.md                     # Сырые Q&A-заметки по ходу обучения
│   └── hybrid_cloning.md          # Гибридный подход: Zero-Shot TTS → синтетический датасет → Piper
├── remote_setup/                  # Скрипты для удалённого обучения на GPU
│   ├── setup_gpu.sh               # Автоустановка зависимостей на Vast.ai / RunPod
│   ├── run_train_remote.sh        # Запуск обучения на удалённом сервере
│   ├── export_onnx_remote.py      # Экспорт чекпоинта в ONNX (с патчем legacy-чекпоинтов)
│   ├── prepare_remote_dataset.py  # Конвертация CSV-метаданных в формат Piper
│   ├── extract_tensorboard.py     # Выгрузка метрик TensorBoard в CSV/PNG
│   ├── start_tensorboard.sh       # Запуск TensorBoard в фоне через tmux
│   └── README.md                  # Инструкция по развертыванию на удалённом GPU
├── sherpa/                        # Конвертация Piper → sherpa-onnx
│   ├── convert_piper_to_sherpa.py # Встраивание метаданных и генерация tokens.txt для sherpa-onnx
│   ├── tokens.txt                 # Таблица фонем (символ → ID)
│   └── espeak-ng-data/            # Фонемные правила для espeak-ng (нужны sherpa-onnx)
├── start_tts.sh                   # Лаунчер локального HTTP-сервера
├── tts_server.py                  # HTTP-сервер озвучки через piper-tts (Python)
└── voice-cloning-tts.md           # Исследование: обзор подходов к клонированию голоса для AAC
```

## Быстрый старт

### Локальное тестирование модели

```bash
# Установка
python3 -m venv .venv
source .venv/bin/activate
pip install piper-tts

# Кладём файлы модели в корень:
#   ru_RU-irina-medium-cloned.onnx
#   ru_RU-irina-medium-cloned.onnx.json

# Запуск HTTP-сервера
./start_tts.sh
# Открыть http://127.0.0.1:8020
```

### Обучение на удалённом GPU

Подробная инструкция — [`remote_setup/README.md`](remote_setup/README.md).

Кратко:
1. Собрать датасет в формате LJSpeech (`wavs/` + `metadata.csv`)
2. Загрузить на Vast.ai/RunPod: `scp` датасет, чекпоинт и `remote_setup/`
3. `./setup_gpu.sh` — установка зависимостей
4. `tmux new -s piper_train && ./run_train_remote.sh` — запуск обучения
5. `export_onnx_remote.py` — экспорт в ONNX

### Конвертация в sherpa-onnx (Android)

```bash
python sherpa/convert_piper_to_sherpa.py \
  --model ru_RU-irina-medium-cloned.onnx \
  --config ru_RU-irina-medium-cloned.onnx.json \
  --out sherpa/
```

Полученную директорию `sherpa/` можно использовать в SherpaTTS/VoxSherpa на Android.

## Технологии

- **Piper TTS** (VITS) — легковесная end-to-end модель, работает на CPU в real-time
- **ONNX** — платформонезависимый формат модели (~60 МБ)
- **sherpa-onnx** — runtime для Android TTS Engine
- **espeak-ng** — фонемизация текста
- **Vast.ai / RunPod / Clore.ai** — аренда GPU для обучения

## Лицензия

MPL 2.0 — разрешено коммерческое использование.
