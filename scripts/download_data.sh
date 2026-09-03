#!/usr/bin/env bash
# Совместимая оболочка над возобновляемым параллельным Python-загрузчиком.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TARGET="${1:-all}"

cd "$REPO_ROOT"
extra=()
if [[ "${KEEP_ARCHIVES:-0}" == "1" ]]; then
  extra+=(--keep-archives)
fi
exec "$PYTHON" -m aic.bootstrap "$TARGET" \
  --root "$REPO_ROOT" \
  --data-dir "${DATA_DIR:-data}" \
  --download-workers "${DOWNLOAD_WORKERS:-12}" \
  --extract-workers "${EXTRACT_WORKERS:-8}" \
  "${extra[@]}"
