# Shared Text Corpora / Общие текстовые корпуса

## English

Text corpora in `resources/corpora/ru/` are speaker-independent and can be reused across any number of voice profiles:

- `ru/train.txt` — **351 unique Russian sentences** (default training corpus in `voices/my_voice/voice.yaml`).
- `ru/demo.txt` — **20 sentences** for quick end-to-end verification.
- `ru/eval.txt` — **3 held-out evaluation sentences** synthesized automatically during ONNX export.

To use a custom corpus, point `"corpus"` in `voices/<voice>/voice.yaml` to your UTF-8 text file (one sentence per line) or CSV (`id,text`). Changing the corpus requires a new dataset ID (or removing the previous generated dataset directory).

---

## Русский

Текстовые корпуса в `resources/corpora/ru/` не привязаны к конкретному человеку и подходят для обучения любых голосов:

- `ru/train.txt` — **351 уникальная русская фраза** (основной корпус по умолчанию в `voices/my_voice/voice.yaml`).
- `ru/demo.txt` — **20 фраз** для быстрой проверки генерации и обучения.
- `ru/eval.txt` — **3 контрольные фразы**, автоматически озвучиваемые при экспорте модели в ONNX.

Чтобы подключить собственный набор фраз, укажите путь к UTF-8 файлу (одна фраза на строку либо CSV `id,text`) в поле `"corpus"` профиля `voices/<voice>/voice.yaml`. После смены корпуса задайте новый ID датасета (или удалите прежний сгенерированный каталог).
