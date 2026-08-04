#!/usr/bin/env bash
set -euo pipefail

ROOT=/workspace/loca_tts
LOGDIR="$ROOT/training"
PIDFILE="$ROOT/tensorboard.pid"

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "TensorBoard already running on PID $(cat "$PIDFILE")"
  exit 0
fi

mkdir -p "$LOGDIR"
nohup tensorboard --logdir "$LOGDIR" --host 0.0.0.0 --port 8080 \
  >"$ROOT/tensorboard.log" 2>&1 &
echo $! > "$PIDFILE"
echo "TensorBoard started: http://localhost:8080 (through SSH tunnel)"
