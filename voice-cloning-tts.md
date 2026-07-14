# Исследование: Клонирование голоса для TTS (цель — AAC для людей с дефектами речи)

Дата: 2026-07-07 (обновлено: акцент на Windows first, Android second)
 
## Контекст

Цель: клонировать голос конкретного человека для использования в TTS. Сценарий — человек с дефектом речи использует TTS для общения, нужен именно его голос, а не robotic default.
 
Платформы: - Windows — приоритет 1 (основная платформа) - Android — приоритет 2 (мобильное использование)
 
Предыдущая попытка зашла в тупик — не было найдено решение для клонирования. Это исследование пересматривает подход.
 
## Часть 1. Подходы к клонированию голоса

### 1.1. Speaker Embeddings (нулевой подход — как делает Silero)

**Концепция:** мультиспикерная TTS-модель + speaker encoder, который извлекает из референсного аудио вектор (embedding), описывающий тембр. Модель генерирует речь в стиле этого вектора.
 
**Как Silero пришёл к 2500+ голосам:** - Базовая модель (v5_cis_base) — мультиспикерная, обученная на большом   датасете. Для каждого спикера есть embedding. - V3 (бот @silero_voice_bot) — вероятно использует zero-shot подход:   speaker encoder извлекает embedding из короткого референсного аудио,   и модель синтезирует речь с этим тембром. - Готовые голоса (aidar, kseniya, xenia, и т.д.) — предобученные эмбеддинги,   запечённые в модель. - "2500+ голосов" в боте — скорее всего zero-shot клонирование + библиотека   готовых референсных аудио.
 
**Плюсы:** - Не требует обучения для нового голоса — нужен только референс - Быстро: эмбеддинг извлекается за миллисекунды - Один маленький эмбеддинг (~512 float) = весь голос
 
**Минусы:** - Качество ниже, чем у fine-tuned модели - Prosody (ритм, интонация) — усреднённый, от базовой модели - Silero не публикует детали архитектуры V3
 
### 1.2. Zero-shot клонирование (XTTS v2, F5-TTS, GPT-SoVITS)

**XTTS v2 (Coqui TTS / coqui-tts):** - 6 секунд референсного аудио → голос без обучения - 17 языков, включая русский - ~2.1 GB модель - ~10-30 сек на фразу на CPU (приемлемо для предгенерации, не real-time) - Fine-tuning улучшает соответствие голоса (особенно акцент) - Лицензия: CPML (только некоммерческое использование!) - Поддерживаемый fork: github.com/idiap/coqui-ai-TTS (пакет coqui-tts)
 
**F5-TTS (SWivid / Shanghai AI Lab):** - 5-15 секунд референсного аудио - Flow matching + Diffusion Transformer (DiT) - Качество сопоставимо с XTTS v2, inference быстрее - Лицензия: CC-BY-NC-4.0 (некоммерческая) - Языки: преимущественно английский и китайский
 
**GPT-SoVITS (RVC-Boss):** - 1 минута аудио для fine-tune, 5 секунд для zero-shot - SOTA по качеству клонирования (сообщество считает лучшим) - Поддержка: EN, CN, JP, KR, Cantonese (русский НЕ в официальном списке!) - Но: кросс-лингвальный режим может работать с русским через язык референса - ONNX экспорт есть в репозитории (onnx_export.py), но не полностью - RTF 0.028 на 4060Ti, 0.526 на CPU M4 — медленнее на мобильном
 
### 1.3. Fine-tuning VITS/Piper (full training)

**Piper TTS (rhasspy/piper):** - VITS архитектура, экспорт в ONNX - Обучение на датасете (минимум ~30 минут аудио для хорошего качества) - Piper Recording Studio для записи датасета - TextyMcSpeechy — утилита для упрощения создания кастомных голосов - ru_RU-irina-medium — есть готовая русская модель (можно fine-tune) - Экспорт в ONNX — встроенный, отлично подходит для Android (sherpa-onnx) - Лицензия: MPL 2.0 (коммерческое использование ОК)
 
**VITS fine-tuning (через Coqui TTS):** - VITS — single-speaker, нужно 30+ минут аудио - Лучшее качество для одного голоса - Экспорт в ONNX возможен
 
### 1.4. Speaker Adaptation (Tortoise-TTS)

 
- Обучение энкодера→синтезатора→вокодера 
- Tortoise: Apache 2.0 (коммерческое использование ОК) 
- Очень высокое качество, но очень медленная генерация 
 
## Часть 2. Путь к Android (ONNX)

### Ключевая цепочка: обучение → ONNX → sherpa-onnx → Android TTS engine

| Модель | ONNX экспорт | Android (sherpa-onnx) | Качество клонирования |
| --- | --- | --- | --- |
| Piper/VITS | Встроенный | Да, прямая поддержка | Хорошее (нужно 30+ мин аудио) |
| XTTS v2 | Возможен, но сложный | Нет готового решения | Отличное (zero-shot) |
| GPT-SoVITS | Есть onnx_export.py | Экспериментально | SOTA, но не для мобильных |
| F5-TTS | Теоретически | Нет | Отличное |
| Silero | Есть (issue #283) | Теоретически | Среднее |

 
### Реалистичный путь для Android:

**Вариант A — Piper TTS fine-tune (рекомендуемый для Android):** 1. Собрать датасет (30+ минут чистого аудио голоса) 2. Использовать Piper Recording Studio или TextyMcSpeechy 3. Fine-tune на базе ru_RU-irina-medium (русский checkpoint) 4. Экспорт в ONNX (встроенный) 5. Загрузить .onnx в SherpaTTS / VoxSherpa на Android 6. Работает офлайн, системный TTS, любая AAC-апп возьмёт
 
**Вариант B — XTTS v2 для предгенерации:** 1. Zero-shot: 6+ секунд аудио → готово 2. Fine-tune для лучшего качества (2-4 часа на GPU) 3. Предгенерация набора фраз → WAV/OGG файлы 4. Файлы загружаются в AAC-приложение (Speech Assistant AAC) 5. Не real-time, но для заготовленных фраз — мгновенно
 
**Вариант C — серверная генерация:** 1. XTTS v2 / GPT-SoVITS на сервере с GPU 2. Android-приложение → API → сервер → аудио 3. Real-time генерация любых фраз 4. Минус: нужен интернет и сервер
 
## Часть 3. GPU для обучения

### Цены на аренду GPU (2025-2026):

| Платформа | GPU | Цена/час | Примечание |
| --- | --- | --- | --- |
| Vast.ai | RTX 4090 | $0.20-0.59 | P2P marketplace, дёшево |
| Vast.ai | RTX A6000 (48GB) | $0.29-0.67 | Много VRAM |
| Vast.ai | RTX 4070 (12GB) | $0.08-0.29 | Бюджжетно |
| RunPod | RTX 4090 | $0.34-0.69 | Надёжнее, дороже |
| Lambda | A100 (80GB) | $1.79 | 99.9% uptime |
| Lambda | H100 | $2.99 | Premium |
| Clore.ai | RTX 4090 | $0.10-0.25 | Самый дешёвый |

 
### Сколько нужно GPU-времени:

 
- **XTTS v2 zero-shot:** 0 часов (не нужно обучение) 
- **XTTS v2 fine-tune:** 2-4 часа на RTX 4090 (5-10 мин аудио) 
- **GPT-SoVITS fine-tune:** ~78 сек SoVITS + ~60 сек GPT на RTX 3080 (1 мин аудио) 
- **Piper/VITS fine-tune:** 6-24 часа (зависит от датасета) 
- **Piper/VITS с нуля:** 24-72 часа 
 
### Оценка стоимости:

 
- XTTS v2 fine-tune на Vast.ai RTX 4090: ~$1-2 (2-4 часа × $0.40) 
- Piper fine-tune на Vast.ai RTX 4090: ~$5-10 (12-24 часа) 
- GPT-SoVITS: копейки (<$1) 
 
## Часть 4. Windows — приоритетная платформа

### 4.1. Локальные TTS-решения для Windows

#### XTTS v2 (кооперативный подход — zero-shot + fine-tune)

Установка на Windows:
 
```pip install coqui-tts
# или из форка Idiap:
pip install git+https://github.com/idiap/coqui-ai-TTS
```
 
Производительность на Windows: - CPU (i5 3550): ~10-30 сек на предложение (~3x slower than real-time) - GPU (RTX 3050+): real-time или быстрее - GPU (RTX 4090): ~0.8 сек генерация (200ms TTFC — time to first chunk) - VRAM: 4-6 GB для XTTS v2 - RAM: ~4 GB
 
Сценарии на Windows: 1. **Zero-shot (проверка голоса):** 6 сек аудио → `tts.tts_to_file(text=..., speaker_wav="ref.wav", language="ru")` — готово 2. **Fine-tune (улучшение качества):** 5-10 мин аудио, 2-4 часа на GPU 3. **Streaming API (real-time):** FastAPI + XTTS v2, 200ms до первого аудио-чанка 4. **GUI:** xtts2-ui (github.com/BoltzmannEntropy/xtts2-ui) — графический интерфейс для клонирования
 
Системная интеграция Windows: - XTTS v2 не является SAPI5-движком. Нужен wrapper. - Вариант: локальный HTTP-сервер (FastAPI) + клиентское приложение - Вариант: SillyTavern XTTS server (daswer123) — API сервер для Windows - SAPI5 wrapper для Piper существует (на Rust), но для XTTS — нет
 
#### Piper TTS на Windows

Установка: - pip install piper-tts (Python, кроссплатформенно) - Готовый piper.exe (C++ бинарник, без Python) — доступен для скачивания - Piper Tray (Windows) — системный трей, читает буфер обмена
 
Производительность: - Real-time на любом CPU (10x faster than real-time на i5 3550) - Не требует GPU вообще - Модель ~63 MB (medium) или ~114 MB (high)
 
Системная интеграция Windows: - SAPI5 wrapper существует (github.com/gوده... на Rust) - Piper HTTP server — локальный API - Piper Tray — чтение из буфера обмена - SAPI5 интеграция через piper-sapi5-rs позволяет использовать в любых   Windows-приложениях, поддерживающих SAPI5
 
#### Silero TTS на Windows

Установка:
 
```pip install silero
# или через torch.hub:
torch.hub.load('snakers4/silero-models', 'silero_tts', language='ru', speaker='v5_5_ru')
```
 
Производительность: - Очень быстрая: генерация за доли секунды - ~500 MB GPU или CPU - Готовые русские голоса: aidar, baya, kseniya, xenia, eugene - НО: клонирование голоса не поддерживается в открытых моделях - V3 (бот) — закрытая архитектура
 
#### GPT-SoVITS на Windows

Установка: - git clone https://github.com/RVC-Boss/GPT-SoVITS - Python 3.10, PyTorch - WebUI встроенный (gradio)
 
Производительность: - RTX 3080: 78 сек SoVITS training + 60 сек GPT training (1 мин аудио) - Inference: RTF 0.028 на 4060Ti (быстрее real-time) - CPU: медленнее, но работает
 
Ограничения: - Русский не в официальном списке языков - ONNX экспорт есть, но не полностью (нет cnhubert) - WebUI только для локального использования
 
### 4.2. Сравнение для Windows-сценария

| Критерий | XTTS v2 | Piper | Silero | GPT-SoVITS |
| --- | --- | --- | --- | --- |
| Клонирование | Zero-shot + fine-tune | Только fine-tune | Нет | Zero-shot + fine-tune |
| Русский | Да (17 языков) | Да (ru_RU-irina) | Да (5 голосов) | Не официально |
| Real-time (CPU) | Нет (3x slower) | Да (10x faster) | Да | Медленнее |
| Real-time (GPU) | Да | Не нужна | Да | Да |
| SAPI5 интеграция | Нет (нужен wrapper) | Есть (Rust) | Нет | Нет |
| GUI | xtts2-ui | Piper Tray | Нет | WebUI (gradio) |
| Сложность установки | pip install | exe или pip | pip install | Сложная |
| Лицензия | CPML (некомм.) | MPL 2.0 (комм.) | MIT (комм.) | MIT (комм.) |
| Размер модели | ~2.1 GB | ~63 MB | ~500 MB | ~150 MB + base |

 
### 4.3. Рекомендуемая архитектура для Windows

**Вариант 1 — максимальное качество клонирования (XTTS v2):**
 
```[Пользователь] → [GUI приложение / WebUI]
                      ↓
                 [FastAPI сервер (localhost:8020)]
                      ↓
                 [XTTS v2 модель]
                      ↓
                 [Аудио → колонки/файл]
```
 
 
- Zero-shot: 6 сек аудио, сразу работает 
- Fine-tune: 5-10 мин аудио, GPU 2-4 часа 
- GUI: xtts2-ui или кастомный (PyQt/Electron) 
- Для интеграции с Windows-приложениями: FastAPI + SAPI5 bridge 
 
**Вариант 2 — максимальная скорость (Piper):**
 
```[Пользователь] → [SAPI5 приложение / Piper Tray / GUI]
                      ↓
                 [piper.exe или piper-tts Python]
                      ↓
                 [ONNX модель (клонированный голос)]
                      ↓
                 [Аудио → колонки]
```
 
 
- Fine-tune на кастомном голосе (30+ мин аудио) 
- Экспорт в ONNX 
- piper.exe — без Python, просто бинарник 
- SAPI5-bridge (Rust) — работает с любыми Windows-приложениями 
- Real-time на любом CPU 
 
**Вариант 3 — гибрид (рекомендуется):**
 
Этап 1 (проверка): XTTS v2 zero-shot → проверяем, что голос клонируется адекватно Этап 2 (качество): XTTS v2 fine-tune → улучшаем соответствие Этап 3 (скорость): Перенос голоса в Piper/VITS fine-tune → ONNX → real-time Этап 4 (интеграция): SAPI5 bridge + GUI приложение
 
## Часть 5. Android — вторичная платформа

### 5.1. Путь после Windows

Если Windows-решение работает, Android — упрощённое продолжение:
 
**Вариант A — предгенерация фраз (самый простой):** - На Windows: XTTS v2 генерирует ~100-500 типовых фраз → OGG файлы - Файлы копируются на Android - Speech Assistant AAC проигрывает файлы по кнопкам - Не real-time, но для заготовленных фраз — мгновенно
 
**Вариант B — Piper ONNX на Android:** - Та же ONNX-модель из Windows-варианта 2 - SherpaTTS / VoxSherpa на Android загружает .onnx - Real-time, офлайн, системный TTS - Любая AAC-апп использует через Android TTS API
 
**Вариант C — серверная генерация (если нужен real-time с любым текстом):** - XTTS v2 сервер (на Windows PC или VPS) → API - Android-приложение → HTTP запрос → аудио - Требует интернет, но генерация любого текста
 
## Часть 6. Рекомендации

### Для целевого сценария (AAC, клонированный голос, Windows first → Android):

**Оптимальный путь — гибридный, 4 этапа:**
 
**Этап 1 — Проверка (zero-shot, Windows, 1 день, $0):** - XTTS v2, 6-12 секунд чистого аудио голоса - `pip install coqui-tts` на Windows - Zero-shot генерация тестовых фраз - Оценка: достаточно ли похож голос? - Если нет — собрать больше аудио и перейти к этапу 2
 
**Этап 2 — Улучшение (fine-tune XTTS v2, Windows/GPU, 1 день, $2):** - Собрать 5-10 минут качественного аудио - Арендовать RTX 4090 на Vast.ai (~$2 за 2-4 часа) - Fine-tune XTTS v2 → лучшее соответствие голоса - Предгенерация набора типовых фраз → OGG файлы - На Android: загрузить в Speech Assistant AAC — готово
 
**Этап 3 — Real-time офлайн (Piper fine-tune → ONNX, 2-3 дня, $10):** - Собрать 30+ минут аудио (можно из звонков/сообщений) - Очистить: noisereduce + Silero VAD - Fine-tune Piper на базе ru_RU-irina-medium - Экспорт в ONNX - Windows: piper.exe + SAPI5 bridge → системный TTS - Android: SherpaTTS / VoxSherpa → системный TTS - Real-time, офлайн, клонированный голос на обеих платформах
 
**Этап 4 — Интеграция (GUI приложение):** - Windows: GUI (PyQt/Electron) + FastAPI сервер - Или: SAPI5 bridge для работы с любыми Windows-приложениями - Android: Speech Assistant AAC с системным TTS из этапа 3
 
### Для Windows (основная платформа):

 
- Этап 1-2: XTTS v2 (pip install, Python, CPU или GPU) 
- Этап 3: Piper (piper.exe, без Python, SAPI5 bridge) 
- GUI: xtts2-ui для тестирования, кастомный для продакшена 
 
### Для Android (вторичная платформа):

 
- После этапа 2: предгенерированные OGG файлы в AAC-приложение 
- После этапа 3: Piper ONNX через SherpaTTS — полноценный real-time 
 
## Часть 7. Ссылки

### Модели и инструменты:

 
- XTTS v2: https://huggingface.co/coqui/XTTS-v2 
- Coqui TTS (fork): https://github.com/idiap/coqui-ai-TTS 
- GPT-SoVITS: https://github.com/RVC-Boss/GPT-SoVITS 
- F5-TTS: https://github.com/SWivid/F5-TTS 
- Piper: https://github.com/rhasspy/piper 
- Piper Training: https://github.com/rhasspy/piper/blob/master/TRAINING.md 
- Piper Recording Studio: https://github.com/rhasspy/piper-recording-studio 
- TextyMcSpeechy (упрощение Piper): https://github.com/domesticatedviking/TextyMcSpeechy 
- Silero Models: https://github.com/snakers4/silero-models 
- Silero ONNX issue: https://github.com/snakers4/silero-models/issues/283 
 
### Windows-специфичные:

 
- Piper SAPI5 (Rust): https://github.com/rhasspy/piper/discussions/577 
- Piper Tray (Windows): https://www.reddit.com/r/selfhosted/comments/16vptuu/piper_texttospeech_in_windows_1011 
- xtts2-ui (GUI): https://github.com/BoltzmannEntropy/xtts2-ui 
- SillyTavern XTTS server (daswer123): https://docs.sillytavern.app/extensions/xtts 
- Piper Windows tutorial (YouTube): https://youtu.be/GGvdq3giiTQ 
- Piper Setup Guide 2026: https://localaimaster.com/blog/piper-tts-setup-guide 
- Coqui TTS на Windows: https://localaimaster.com/models/coqui-tts 
 
### Android TTS engines:

 
- SherpaTTS (F-Droid): https://f-droid.org/packages/org.woheller69.ttsengine 
- VoxSherpa: https://github.com/CodeBySonu95/VoxSherpa-TTS 
- sherpa-onnx APKs: https://k2-fsa.github.io/sherpa/onnx/tts/apk-engine.html 
- RHVoice: https://rhvoice.org 
 
### AAC приложения:

 
- Speech Assistant AAC: https://play.google.com/store/apps/details?id=nl.asoft.speechassistant 
 
### Русские модели для Piper:

 
- ru_RU-irina-medium: https://huggingface.co/Trelis/piper-ru-ru-irina-medium 
 
### GPU rental:

 
- Vast.ai: https://vast.ai/pricing 
- RunPod: https://www.runpod.io/pricing 
- Clore.ai: https://blog.clore.ai/gpu-cloud-pricing-comparison 
 
### Статьи:

 
- Voice Cloning для AAC (XTTS v2): https://semenov.work/posts/voice-cloning 
- Coqui TTS обучение: https://botmonster.com/ai/train-custom-text-to-speech-voice-coqui-tts 
- Piper custom voice: https://ssamjh.nz/create-custom-piper-tts-voice 
- GPT-SoVITS ONNX экспорт: https://medium.com/axinc-ai/gpt-sovits-a-zero-shot-speech-synthesis-model-with-customizable-fine-tuning-e4c72cd75d87 
 
### Лицензии (важно!):

 
- XTTS v2: CPML — НЕ коммерческое 
- F5-TTS: CC-BY-NC-4.0 — НЕ коммерческое 
- Piper/VITS: MPL 2.0 — коммерческое ОК 
- GPT-SoVITS: MIT — коммерческое ОК 
- Tortoise-TTS: Apache 2.0 — коммерческое ОК 
- Silero: MIT — коммерческое ОК
