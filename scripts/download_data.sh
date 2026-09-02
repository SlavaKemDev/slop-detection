#!/usr/bin/env bash
# Загрузка официальных архивов конкурса с возобновлением и проверкой ZIP.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data_raw}"
BASE_URL="${AIC_DATA_URL:-https://huggingface.co/datasets/QwertyNice/Digital_Detective_AIC2026/resolve/main}"
TARGET="${1:-all}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$DATA_DIR/archives" "$DATA_DIR/extracted"

download_and_extract() {
  local archive="$1"
  local path="$DATA_DIR/archives/$archive"
  local marker="$DATA_DIR/extracted/.$archive.done"

  if [[ -f "$marker" ]]; then
    echo "$archive уже распакован"
    return
  fi
  echo "загрузка/проверка $archive"
  curl -fL --retry 5 --retry-all-errors --continue-at - \
    --output "$path" "$BASE_URL/$archive"
  "$PYTHON" -m zipfile -t "$path"
  echo "распаковка $archive"
  "$PYTHON" -m zipfile -e "$path" "$DATA_DIR/extracted"
  touch "$marker"
  if [[ "${KEEP_ARCHIVES:-0}" != "1" ]]; then
    rm -f "$path"
  fi
}

case "$TARGET" in
  train) archives=(train_stage1.zip) ;;
  test) archives=(test_stage1.zip) ;;
  all) archives=(train_stage1.zip test_stage1.zip) ;;
  *) echo "использование: $0 [train|test|all]" >&2; exit 2 ;;
esac

for archive in "${archives[@]}"; do
  download_and_extract "$archive"
done
echo "данные распакованы в $DATA_DIR/extracted"
