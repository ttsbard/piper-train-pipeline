#!/usr/bin/env bash
set -eo pipefail

# === Настройки уведомлений (опционально) ===
# Если вы хотите получать уведомления на почту или телефон при окончании/падении обучения:
# 1. Для Email: укажите вашу почту.
# 2. Для Push-уведомлений: укажите произвольное уникальное имя темы (topic), установите приложение ntfy на телефон и подпишитесь на эту тему.
NOTIFICATION_EMAIL="aleshair@gmail.com"        # e.g., "your-email@example.com"
NOTIFICATION_NTFY_TOPIC=""    # e.g., "loca_tts_training_aefimov"

echo "=== Запуск обучения Piper TTS ==="
echo "Датасет: /root/dataset"
echo "Чекпоинт: /root/ru_RU-irina-medium.ckpt"
echo "Конфигурация: /root/config.json"

# Логируем время старта
START_TIME=$(date)

# Запуск тренировки через python-патч
set +e
python3 /root/run_train.py fit \
  --data.csv_path /root/dataset/metadata.csv \
  --data.cache_dir /root/dataset/cache \
  --data.audio_dir /root/dataset/wavs \
  --data.espeak_voice ru \
  --data.config_path /root/config.json \
  --data.voice_name ru_RU-irina-medium \
  --data.batch_size 32 \
  --trainer.accelerator gpu \
  --trainer.devices 1 \
  --trainer.max_epochs 10000 \
  --ckpt_path /root/ru_RU-irina-medium.ckpt
EXIT_CODE=$?
set -e

# Формируем сообщение
END_TIME=$(date)
if [ $EXIT_CODE -eq 0 ]; then
  MSG="Обучение Piper TTS успешно завершено! Старт: $START_TIME, Конец: $END_TIME"
else
  MSG="ВНИМАНИЕ: Обучение Piper TTS упало с кодом ошибки $EXIT_CODE! Старт: $START_TIME, Конец: $END_TIME"
fi

echo "=== Обучение завершено с кодом $EXIT_CODE ==="

# Отправка уведомлений
if [ -n "$NOTIFICATION_NTFY_TOPIC" ]; then
  echo "Отправка push-уведомления в ntfy.sh/$NOTIFICATION_NTFY_TOPIC..."
  curl -d "$MSG" "https://ntfy.sh/$NOTIFICATION_NTFY_TOPIC" || true
fi

if [ -n "$NOTIFICATION_EMAIL" ]; then
  echo "Отправка Email-уведомления на $NOTIFICATION_EMAIL..."
  # ntfy позволяет отправлять email через заголовки X-Email или Email
  curl -H "Email: $NOTIFICATION_EMAIL" -H "Title: Piper TTS Training Status" -d "$MSG" "https://ntfy.sh/piper-tts-notifier-route" || true
fi

exit $EXIT_CODE
