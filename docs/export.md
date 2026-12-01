# Экспорт ONNX и sherpa-onnx

`07_export.py` принимает путь run и селектор checkpoint `best`, `last` или явный путь внутри его checkpoints. Если `best` ещё нет, укажите `last` явно. Выбор файла и SHA256 фиксируются в manifest экспорта.

Используется legacy ONNX exporter с явным `dynamo=False`: длительность аудио зависит от предсказаний модели. После экспорта проверяются ONNX graph, выполнение ONNX Runtime и синтез контрольных фраз через публичный API Piper. До прохождения проверок каталог помечен `.incomplete`; неуспех сохраняет статус failed. Прежний экспорт не перезаписывается.

В готовом каталоге: `model.onnx`, `model.onnx.json` (также копия `config.json` для явного выбора), `manifest.json` с версиями и происхождением, контрольные WAV в `samples/`. `08_synthesize.py` проверяет checksum модели/конфига и синтезирует `--text` или `--text-file`. Для переноса используйте модель и конфигурацию вместе.

`--format sherpa` дополнительно создаёт `sherpa/` с моделью, встроенными метаданными, `tokens.txt` и `espeak-ng-data/`. Путь к espeak определяется из пакета Piper или `ESPEAK_DATA_PATH`. Конвертер не добавляет выдуманные token IDs за пределами embedding модели. Несовместимые многосимвольные элементы карты фонем отражаются в ограничениях пакета; проверка конкретного Android runtime выполняется отдельно.

Пакет с `espeak-ng-data/` рассчитан на frontend sherpa-onnx **1.x**. В sherpa-onnx 2.x phonemization вынесена из runtime: требуется отдельный phonemizer либо lexicon/frontend согласно [инструкции миграции](https://k2-fsa.github.io/sherpa/onnx/faqs/update-v1.x-to-v2.x-espeak-ng.html). Сам ONNX остаётся доступен для Piper. Совместимость с 2.x и Android здесь не объявляется проверенной.

Smoke-синтез подтверждает работоспособность файлов, но не качество голоса. Сравнивайте checkpoints прослушиванием одних и тех же фраз. Каждая версия результата хранится отдельно.
