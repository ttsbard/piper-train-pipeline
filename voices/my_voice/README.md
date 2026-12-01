# Исходные записи my_voice

Положите сюда `references/ref_01.wav`, а рядом `references/ref_01.txt` — точную расшифровку речи в записи, UTF-8. Аудио и текст автоматически исключены из Git.

`voice.yaml` уже настроен на один референс. Для нескольких записей этого же человека добавьте `ref_02.wav`/`ref_02.txt` и соответствующий элемент в `references` профиля. Для другого человека создайте отдельную папку и другой `voice_id`.

Из корня репозитория:

```powershell
python scripts/03_prepare_dataset.py --source generate --voice my_voice --dataset my_voice-ru-v1
python scripts/04_validate_dataset.py --dataset my_voice-ru-v1
python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default
```

`resources/texts/train.txt` содержит 351 уникальную фразу; короткий пример из 20 фраз находится в `resources/texts/demo.txt`. Можно указать в профиле свой корпус. Изменённый корпус или референс требует нового dataset ID.
