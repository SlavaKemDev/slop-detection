#!/usr/bin/env bash
# Launch committed experiment code on the agreed server; never print credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a
source .env
set +a
export OMP_NUM_THREADS=4 NO_ALBUMENTATIONS_UPDATE=1
export COMET_LOGGING_CONSOLE=off COMET_LOG_CODE=false COMET_LOG_ENV_DETAILS=false
exec python "$@"
