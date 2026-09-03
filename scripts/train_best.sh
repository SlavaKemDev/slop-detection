#!/usr/bin/env bash
# Одна команда для data bootstrap, обучения, Comet logging и submission.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-$REPO_ROOT/configs/train_best.yaml}"

cd "$REPO_ROOT"
exec "$PYTHON" -m aic.launch --root "$REPO_ROOT" --config "$CONFIG" "$@"
