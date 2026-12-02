# Documentation / Документация

## User documentation / Пользовательская документация

**[English](en/README.md) | [На русском](ru/README.md)**

| Section / Раздел | English | Русский |
| --- | --- | --- |
| Quick start / Быстрый старт | [Main README](../README.md#english) | [Главный README](../README.md#русский) |
| Setup / Окружение | [Environment setup](en/environment-setup.md) | [Установка окружения и моделей](ru/environment-setup.md) |
| Datasets / Датасеты | [Dataset preparation](en/dataset-preparation.md) | [Подготовка датасетов и профилей голоса](ru/dataset-preparation.md) |
| Training / Обучение | [Training and TensorBoard](en/training.md) | [Обучение и мониторинг в TensorBoard](ru/training.md) |
| Resume / Продолжение | [Checkpoints and resume](en/resume.md) | [Чекпоинты и продолжение обучения](ru/resume.md) |
| Export & tuning / Экспорт и звук | [Export and inference tuning](en/export-and-tuning.md) | [Экспорт в ONNX и подстройка звучания](ru/export-and-tuning.md) |
| Configuration / Настройки `.env` | [Pipeline configuration](en/pipeline-configuration.md) | [Конфигурация пайплайна](ru/pipeline-configuration.md) |
| Timing / Учёт времени | [Voice time tracking](en/time-tracking.md) | [Учёт времени создания голоса](ru/time-tracking.md) |

User guides are maintained symmetrically in `en/` and `ru/`.
Актуальные пользовательские руководства поддерживаются симметрично в `en/` и `ru/`.

## Research and notes in Russian / Исследования и заметки на русском

Research notes, checkpoint surveys, and future design plans remain in Russian. They are not required for ordinary usage.

Исследовательские заметки, обзор базовых чекпоинтов и планы развития ведутся на русском языке. Для обычного запуска пайплайна они не требуются.

- [Обзор исследований](./research/README.md)
  - [Гибридное клонирование голоса](./research/hybrid-cloning.md) · [PDF](./research/hybrid-cloning.pdf)
  - [Базовые русские чекпоинты Piper](./research/checkpoint-research.md)
  - [План двуязычного обучения RU+EN](./research/bilingual-training.md)
