#!/usr/bin/env bash
# Resume the interrupted pilot from its last complete epoch on the cheaper GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
data_dir=${FINAL_DATA_DIR:-/workspace/final-data}
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
checkpoint="$run_dir/b4-768-moe/last.pth"
[[ -f "$checkpoint" && -f "$data_dir/index.csv" ]] || { echo 'Checkpoint and fixed manifest required.' >&2; exit 1; }
bash scripts/run_comet.sh -m aic.train --data "$data_dir" --index "$data_dir/index.csv" \
  --prepared-index --native-val --encoder timm-efficientnet-b4 --encoder-weights none --decoder unet --size 768 \
  --epochs 10 --batch-size 8 --epoch-samples 12000 --num-workers 6 --channels-last \
  --lr 0.0002 --ema-decay 0.99 --neg-fraction 0.3 --stage2-fraction 0.75 --aug-preset base \
  --num-experts 2 --resume "$checkpoint" --out "$run_dir/b4-768-moe" \
  --comet-project aiijc26-slava-stage2-eda-moe --comet-name b4-768-moe
