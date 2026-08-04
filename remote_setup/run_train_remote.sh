#!/usr/bin/env bash
set -euo pipefail

ROOT=/workspace/loca_tts
DATASET="$ROOT/dataset_marina_kitagawa_22050"
CSV="$DATASET/metadata.piper.csv"
CACHE="$DATASET/cache"
AUDIO="$DATASET/wavs"
CONFIG="$ROOT/ru_RU-marina-medium.json"
BASE_CHECKPOINT="$ROOT/ru_RU-irina-medium.ckpt"
mkdir -p "$ROOT/training"
# После перезапуска продолжаем с самого свежего чекпоинта, если он есть.
LATEST_CHECKPOINT="$(find "$ROOT/training" -type f -name '*.ckpt' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
CHECKPOINT="${CHECKPOINT:-${LATEST_CHECKPOINT:-$BASE_CHECKPOINT}}"

python3 "$ROOT/remote_setup/prepare_remote_dataset.py"
mkdir -p "$CACHE"

echo "Dataset: $DATASET"
echo "Rows: $(wc -l < "$CSV")"
echo "Checkpoint: $CHECKPOINT"
echo "Logs: $ROOT/training"

exec python3 "$ROOT/remote_setup/run_train.py" fit \
  --data.csv_path "$CSV" \
  --data.cache_dir "$CACHE" \
  --data.audio_dir "$AUDIO" \
  --data.espeak_voice ru \
  --data.config_path "$CONFIG" \
  --data.voice_name ru_RU-marina-medium \
  --data.batch_size 16 \
  --data.validation_split 0.1 \
  --data.num_test_examples 3 \
  --trainer.accelerator gpu \
  --trainer.devices 1 \
  --trainer.default_root_dir "$ROOT/training" \
  --trainer.max_epochs 10000 \
  --ckpt_path "$CHECKPOINT"
