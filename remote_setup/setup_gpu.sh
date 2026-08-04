#!/usr/bin/env bash
# Reusable setup script for remote GPU instance (Vast.ai, RunPod, etc.)
set -eo pipefail

echo "=== 1. Установка системных зависимостей (APT) ==="
apt-get update
apt-get install -y build-essential libespeak-ng-dev tmux ninja-build curl git

echo "=== 2. Клонирование репозитория OHF-Voice/piper1-gpl ==="
rm -rf /root/piper1-gpl
git clone https://github.com/OHF-Voice/piper1-gpl /root/piper1-gpl

echo "=== 3. Патч setup.py для исправления отсутствующих sub-packages ==="
python3 -c "
with open('/root/piper1-gpl/setup.py', 'r') as f:
    text = f.read()
# Добавляем в список пакетов train.vits
text = text.replace('\"piper.train\"', '\"piper.train\", \"piper.train.vits\"')
with open('/root/piper1-gpl/setup.py', 'w') as f:
    f.write(text)
"

echo "=== 4. Установка scikit-build и других зависимостей сборки в Python ==="
pip install scikit-build cmake ninja

echo "=== 5. Сборка и глобальная установка piper-tts с C-расширениями ==="
cd /root/piper1-gpl
# Чистим кэш сборки
rm -rf _skbuild build
# Установка без изоляции для использования установленного ninja и cmake
pip install --no-build-isolation .[train]

echo "=== 6. Компиляция модуля monotonic_align ==="
bash /root/piper1-gpl/build_monotonic_align.sh
# build_monotonic_align.sh собирает .so в исходном дереве, но не всегда
# устанавливает его внутрь уже установленного wheel.
mkdir -p /opt/conda/lib/python3.10/site-packages/piper/train/vits/monotonic_align
cp -a /root/piper1-gpl/src/piper/train/vits/monotonic_align/. \
  /opt/conda/lib/python3.10/site-packages/piper/train/vits/monotonic_align/

echo "=== Настройка завершена! ==="
