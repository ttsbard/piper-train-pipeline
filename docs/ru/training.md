# Обучение и мониторинг в TensorBoard

Основной быстрый старт: [README](../../README.md#русский) · Продолжение обучения: [Чекпоинты и продолжение](resume.md)

## Запуск обучения

```powershell
python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment default
```

Для быстрой технической проверки (буквально несколько шагов, чтобы убедиться, что видеокарта, окружение и датасет работают без ошибок):

```powershell
python scripts/05_train.py --voice my_voice --dataset my_voice-ru-v1 --experiment smoke
```

> `smoke` проверяет только работоспособность цепочки — за несколько шагов голос ещё не успеет обучиться. Для реального обучения запускайте `--experiment default`.

Каждый вызов `05_train.py` начинает новый fine-tune от базового чекпоинта Piper `.ckpt` (с новыми состояниями оптимизаторов и счётчиками с нуля) и создаёт отдельную папку запуска:

```text
runs/<voice>/<experiment>/<run_id>/
```

Внутри сохраняются `resolved_config.yaml`, `run.json`, сгенерированный Piper `config.json` с картой фонем, логи и каталог `checkpoints/`. Чтобы продолжить уже начатый запуск, используйте `06_resume.py`. Один файл `.ckpt` весит ~0.8–1.0 ГБ, поэтому полный прогон `default` обычно занимает **~6–13 ГБ** в `runs/` (для сравнения: датасет в `datasets/` занимает ~65 МБ, а готовый экспорт в `exports/` — ~65–150 МБ).

## Настройка экспериментов и переопределение флагов

Профили экспериментов лежат в `configs/experiments/<name>.yaml` (`default.yaml` и `smoke.yaml`). Чтобы сделать свой пресет, скопируйте `configs/experiments/default.yaml` под новым именем (например, `configs/experiments/long.yaml`) и передайте `--experiment long`.

Основные параметры:
- `batch_size`, `num_workers`, `precision`
- `max_epochs`, `max_steps` (`-1` отключает лимит шагов; в архитектуре VITS два оптимизатора, поэтому `global_step` в Lightning увеличивается на каждый шаг оптимизатора)
- `learning_rate`, `learning_rate_d`
- `checkpoint_every_steps`, `keep_periodic`, `keep_best`, `monitor`, `monitor_mode`

Частые параметры можно переопределить прямо в командной строке: `--batch-size`, `--max-steps`, `--max-epochs`, `--device`.

Обучение читает фиксированные списки `splits/{train,val,test}.txt`, созданные валидатором `04_validate_dataset.py`, а кэш предобработки привязан к отпечатку (fingerprint) данных. График `val_loss` помогает отслеживать сходимость, но **итоговое качество голоса всегда оценивается на слух**.

## TensorBoard

`05_train.py` и `06_resume.py` автоматически поднимают TensorBoard и печатают его локальный URL до старта эпох (начиная с `TENSORBOARD_PORT=6006`, а если порт занят — перебирая следующие 29 портов; адрес и PID сохраняются в `tensorboard.json`).

- Текстовые логи: `logs/train.log` и `logs/tensorboard-process.log` внутри каталога `run`.
- На удалённой машине пробросьте порт через SSH-туннель: `ssh -L 6006:127.0.0.1:6006 user@host`.
- После завершения обучения TensorBoard остаётся запущенным для просмотра графиков. Остановить его можно командой:

```powershell
python scripts/06_resume.py --run runs/my_voice/default/MY_RUN --stop-dashboard
```
