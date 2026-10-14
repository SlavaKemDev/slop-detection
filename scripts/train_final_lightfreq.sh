#!/usr/bin/env bash
# Run on the agreed GPU server after both pilots, choosing their winning architecture.
set -euo pipefail
cd "$(dirname "$0")/.."
num_experts=${1:?Usage: bash scripts/train_final_lightfreq.sh <winning num-experts: 1 or 2>}
case "$num_experts" in
  1) run_name=b4-768-single-lightfreq ;;
  2) run_name=b4-768-moe-lightfreq ;;
  *) echo 'num-experts must be 1 or 2' >&2; exit 1 ;;
esac
data_dir=${FINAL_DATA_DIR:-/workspace/final-data}
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
[[ -f "$data_dir/index.csv" ]] || { echo 'Prepared final manifest required; this recipe does not download data.' >&2; exit 1; }
[[ ! -e "$run_dir/$run_name" ]] || { echo 'Run output already exists; preserve its checkpoints.' >&2; exit 1; }
set -a
source .env
set +a
export OMP_NUM_THREADS=4
export NO_ALBUMENTATIONS_UPDATE=1
export COMET_LOGGING_CONSOLE=off
export COMET_LOG_CODE=false
export COMET_LOG_ENV_DETAILS=false
mkdir -p "$run_dir"
python -m aic.train --data "$data_dir" --index "$data_dir/index.csv" --prepared-index --native-val \
  --encoder timm-efficientnet-b4 --decoder unet --size 768 --epochs 10 \
  --batch-size 8 --epoch-samples 12000 --num-workers 6 --channels-last \
  --lr 0.0002 --ema-decay 0.99 --neg-fraction 0.3 --stage2-fraction 0.75 \
  --aug-preset base --stage2-aug-preset lightfreq --num-experts "$num_experts" \
  --out "$run_dir/$run_name" --comet-project aiijc26-slava-stage2-eda-moe --comet-name "$run_name"
