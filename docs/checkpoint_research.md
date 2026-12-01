# Базовые checkpoints: проверка 2026-12-01

## Irina: уточнение вариантов

Для обучения нужен PyTorch `.ckpt` с совместимой конфигурацией. Готовая пара `.onnx` + `.onnx.json` предназначена для синтеза и не заменяет тренировочный checkpoint.

В [официальной папке Irina](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/main/ru/ru_RU/irina/medium) на дату проверки найден **один** тренировочный файл: `epoch=4139-step=929464.ckpt`, 845 898 392 байта. Именно он закреплён в нашем реестре. Отдельно доступна [готовая ONNX Irina](https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU/irina/medium).

Пользователь указал, что нужны два варианта checkpoint. Имя/источник второго `.ckpt` уточняется: второй независимый тренировочный файл Irina в проверенном официальном каталоге не обнаружен. До подтверждения не добавляем в реестр вымышленную альтернативу и не называем ONNX вторым тренировочным checkpoint. Любую другую совместимую пару можно задать через `PIPER_BASE_CHECKPOINT` и `PIPER_BASE_CONFIG`.

## Другие официальные русские базы

В [официальном русском каталоге](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/main/ru/ru_RU) доступны:

| Голос | Тренировочный файл | Размер |
| --- | --- | --- |
| Irina medium | `epoch=4139-step=929464.ckpt` | 845 898 392 байта |
| Ruslan medium | `epoch=2436-step=1724372.ckpt` | 845 898 392 байта |
| Denis medium | `epoch=1999-step=92000.ckpt` | 849 329 588 байт |
| Dmitri medium | `epoch=1999-step=92000.ckpt` | 849 329 588 байт |

Это альтернативы исходного голоса, а не доказанно более новые или лучшие версии Irina. Перед заменой базы нужны её собственный config, проверка архитектуры и пробный fine-tune/export. Поиск не подтвердил новую официальную версию тренировочного checkpoint Irina.

## Более свежие сторонние публикации

Проверены списки файлов через Hugging Face API; веса не скачивались и не выполнялись.

| Репозиторий | Последнее обновление | Что найдено | Статус для нашего процесса |
| --- | --- | --- | --- |
| [rraaww/ru_piper](https://huggingface.co/rraaww/ru_piper/tree/main) | 2026-10-17 | `anton.ckpt`, `mari.ckpt`, множество русских ONNX | Кандидаты для исследования; совместимость, качество и соответствующая конфигурация не проверены |
| [cyttic/lecturer-ru-piper-synth](https://huggingface.co/cyttic/lecturer-ru-piper-synth/tree/main) | 2026-11-14 | `resume.ckpt`, ONNX и JSON | Более свежая публикация с тренировочным файлом; метаданных недостаточно для выбора базой по умолчанию |
| [dhammagift/piper-ru-puriso](https://huggingface.co/dhammagift/piper-ru-puriso/tree/main) | 2026-10-20 | ONNX, JSON, samples, лицензия; `.ckpt` не найден | Готовый голос для inference, не готовая база fine-tune |

[digitalfiz/updated-piper-checkpoints](https://huggingface.co/datasets/digitalfiz/updated-piper-checkpoints/tree/main), несмотря на название, на дату проверки содержит только `.gitattributes`; пригодных весов там не найдено.

Дата обновления страницы сама по себе не доказывает свежесть обучения или качество модели. До измерений на одном и том же датасете оставляем проверенную Irina базой по умолчанию. Следующий шаг для новых кандидатов — изучить model card/config, проверить параметры checkpoint в изолированном окружении и сравнить короткие fine-tune на одинаковых splits и контрольных фразах.
