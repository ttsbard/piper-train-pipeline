# Установка окружений

Основной гайд — [README](../README.md), правила путей — [pipeline_configuration](pipeline_configuration.md).

## Профили

| Профиль setup | Каталог по умолчанию | Назначение |
| --- | --- | --- |
| `core` | `.venv/` | Настройки, подготовка готового датасета и validator |
| `train` | `.venv/` | Piper, PyTorch, Lightning, TensorBoard и ONNX |
| `export` | `.venv/` | Экспорт checkpoint, runtime и контрольный синтез |
| `generator` | `.venv-generator/` в `.env.example` | VoxCPM2 и подготовка синтетического набора |

Для начала достаточно `python scripts/00_setup.py --profile train`. Core, созданный раньше, дополняется явным `--profile train --install`. Существующие внешние окружения задаются через `VENV_PATH` и `GENERATOR_VENV_PATH`; setup не пересоздаёт их. Проверка: `python scripts/01_doctor.py --stage train` либо `--stage generate`.

## Python и системные зависимости

Для тяжёлых профилей используйте Python 3.11 или 3.12. Интерпретатор создания можно указать через `--python C:/Python311/python.exe` либо `--python python3.11`; каталог — через `--venv`. Чтобы следующие стадии использовали этот каталог, задайте его также в `.env`.

На Linux/WSL нужны `python3-venv` и компилятор, например `sudo apt-get install python3-venv build-essential`. На Windows для Cython extension нужен Visual Studio Build Tools с компонентом Desktop development with C++. Setup собирает недостающий `monotonic_align` из исходников Piper 1.6.0 с проверкой SHA256; сборка идёт в локальном `cache/native/`, результат устанавливается в выбранный venv.

Версии прямых зависимостей закреплены в `requirements/`. Это профили для pip, а не полный lock всех транзитивных зависимостей. Проверенное локальное окружение и фактические версии прогонов фиксируются в `run.json` и отчёте реализации в `.work/`. Piper — 1.6.0, Lightning — 2.6.5, PyTorch — 2.11.0, VoxCPM — 2.0.3. Upstream: [Piper training](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md), [отдельная сборка alignment](https://github.com/OHF-Voice/piper1-gpl/blob/main/build_monotonic_align.sh), [VoxCPM](https://github.com/OpenBMB/VoxCPM).

## GPU

NVIDIA GPU ускоряет генерацию и обучение. Сборка PyTorch должна подходить к драйверу; setup не устанавливает драйвер и не меняет общие CUDA-инсталляции. Doctor показывает `torch.cuda.is_available()` и имя карты. `TRAIN_DEVICE=auto` выбирает доступную CUDA или CPU; `--device cpu` подходит для отладки. Если установлен CPU-only PyTorch, установите подходящую CUDA-сборку в выбранное окружение по [официальной инструкции PyTorch](https://pytorch.org/get-started/locally/) и проверьте doctor повторно.

Windows и WSL требуют отдельных venv и разных форматов путей. `.venv` Windows не используется как Linux окружение. Веса и WAV можно читать с общего диска при корректных путях.

## Модели и offline

`02_download_models.py --for train` получает только базовый Piper checkpoint и его конфиг; `--for generate` — VoxCPM2. Примерный объём: базовый checkpoint 846 МБ, генератор около 5 ГБ. SHA256 и закреплённые revisions находятся в `configs/models.lock.json`. При готовых локальных путях загрузок нет.

`OFFLINE=true` запрещает загрузки моделей. Новый setup с установкой pip-пакетов требует доступных пакетов в pip-кэше или настроенного локального index; offline не обещает установить отсутствующие зависимости из ничего. Сборка alignment в offline требует уже сохранённого проверенного архива исходников.

Непустой каталог без `pyvenv.cfg` не перезаписывается. Если версия Python или зависимости существующего окружения не подходят, выберите другой путь либо явно выполните setup с `--install`. Временные ошибки загрузок не исправляются отключением TLS-проверки.
