#!/usr/bin/env bash
# Compare family specialization from trained EMA weights after both original pilots.
set -euo pipefail
cd "$(dirname "$0")/.."
num_experts=${1:?Usage: bash scripts/train_final_warm_moe.sh <1 control or 2 MoE>}
case "$num_experts" in
  1) run_name=b4-768-single-warm ;;
  2) run_name=b4-768-moe-warm ;;
  *) echo 'num-experts must be 1 or 2' >&2; exit 1 ;;
esac
data_dir=${FINAL_DATA_DIR:-/workspace/final-data}
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
parent="$run_dir/b4-768-single/best.pth"
output="$run_dir/$run_name"
[[ -f "$parent" && -f "$data_dir/index.csv" ]] || { echo 'Completed baseline and fixed manifest required.' >&2; exit 1; }
[[ ! -e "$output" ]] || { echo 'Preserve existing warm run.' >&2; exit 1; }
bash scripts/run_comet.sh -m aic.train --data "$data_dir" --index "$data_dir/index.csv" \
  --prepared-index --native-val --encoder timm-efficientnet-b4 --encoder-weights none --decoder unet --size 768 \
  --epochs 6 --batch-size 8 --epoch-samples 12000 --num-workers 6 --channels-last \
  --lr 0.00005 --ema-decay 0.99 --neg-fraction 0.3 --stage2-fraction 0.75 \
  --aug-preset base --num-experts "$num_experts" --init-from "$parent" --init-from-ema --out "$output" \
  --comet-project aiijc26-slava-stage2-eda-moe --comet-name "$run_name"
