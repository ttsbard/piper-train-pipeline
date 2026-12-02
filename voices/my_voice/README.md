# Voice Profile Template (`my_voice`) / Шаблон профиля голоса (`my_voice`)

## English

1. Place a clean single-speaker audio clip (`10–30 s`, mono WAV) at `references/ref_01.wav` and its exact UTF-8 transcript at `references/ref_01.txt`. Files inside `references/` are automatically ignored by Git.
   - If your recording is an MP3 file, convert it first from the repository root:
     ```powershell
     python scripts/02_convert_reference.py --input voices/my_voice/references/sample.mp3 --output voices/my_voice/references/ref_01.wav
     ```
2. For multiple clips of the **same** speaker, add `ref_02.wav` / `ref_02.txt`, list them under `"references"` in `voice.yaml`, and optionally switch `"reference_strategy"` to `"round_robin"`. For a **different** person, create a separate folder (e.g. `voices/alice/`) with its own `voice_id`.
3. Generate, validate, and train from the repository root:
   ```powershell
   python scripts/03_prepare_dataset.py --voice my_voice
   python scripts/04_validate_dataset.py --dataset my_voice-ru-v1
   python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default
   ```

---

## Русский

1. Положите чистую запись речи одного диктора (`10–30 сек`, mono WAV) в `references/ref_01.wav`, а рядом — точную расшифровку произнесённого текста в UTF-8 (`references/ref_01.txt`). Все файлы внутри `references/` автоматически исключены из Git.
   - Если исходная запись в MP3, сначала конвертируйте её из корня репозитория:
     ```powershell
     python scripts/02_convert_reference.py --input voices/my_voice/references/sample.mp3 --output voices/my_voice/references/ref_01.wav
     ```
2. Для нескольких записей **этого же** человека добавьте `ref_02.wav` / `ref_02.txt`, перечислите их в `"references"` внутри `voice.yaml` и при желании переключите `"reference_strategy"` на `"round_robin"`. Для **другого** человека создайте отдельную папку (например, `voices/alice/`) со своим `voice_id`.
3. Сгенерируйте датасет, проверьте его и запустите обучение из корня репозитория:
   ```powershell
   python scripts/03_prepare_dataset.py --voice my_voice
   python scripts/04_validate_dataset.py --dataset my_voice-ru-v1
   python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default
   ```
