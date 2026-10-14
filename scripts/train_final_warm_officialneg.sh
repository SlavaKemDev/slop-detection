#!/usr/bin/env bash
# Change only stage1 clean-type weights against the single-head warm control.
set -euo pipefail
cd "$(dirname "$0")/.."
data_dir=${FINAL_DATA_DIR:-/workspace/final-data}
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
parent="$run_dir/b4-768-single/best.pth"
run_name=b4-768-single-warm-officialneg
output="$run_dir/$run_name"
[[ -f "$parent" && -f "$data_dir/index.csv" ]] || { echo 'Completed baseline and fixed manifest required.' >&2; exit 1; }
[[ ! -e "$output" ]] || { echo 'Preserve existing official-negative run.' >&2; exit 1; }
bash scripts/run_comet.sh -m aic.train --data "$data_dir" --index "$data_dir/index.csv" \
  --prepared-index --native-val --encoder timm-efficientnet-b4 --encoder-weights none --decoder unet --size 768 \
  --epochs 6 --batch-size 8 --epoch-samples 12000 --num-workers 6 --channels-last \
  --lr 0.00005 --ema-decay 0.99 --neg-fraction 0.3 --stage2-fraction 0.75 --stage1-official-neg-fraction 0.5 \
  --aug-preset base --num-experts 1 --init-from "$parent" --init-from-ema --out "$output" \
  --comet-project aiijc26-slava-stage2-eda-moe --comet-name "$run_name"
