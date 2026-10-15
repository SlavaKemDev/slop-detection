#!/usr/bin/env bash
# Adapt the successful stage1 forensic-decoder recipe; use no stage1-trained weights.
set -euo pipefail
cd "$(dirname "$0")/.."
data_dir=${FINAL_DATA_DIR:-/workspace/final-data}
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
run_name=maxvit-576-fusion-posdice
output="$run_dir/$run_name"
[[ -f "$data_dir/index.csv" ]] || { echo 'Prepared final manifest required; this recipe does not download data.' >&2; exit 1; }
[[ ! -e "$output" ]] || { echo 'Run output already exists; preserve its checkpoints.' >&2; exit 1; }
bash scripts/run_comet.sh -m aic.train --data "$data_dir" --index "$data_dir/index.csv" \
  --prepared-index --native-val --encoder tu-maxvit_tiny_tf_512.in1k --encoder-weights imagenet \
  --encoder-normalization --forensic-fusion --positive-only-dice \
  --decoder unet --decoder-channels 64 32 16 8 8 --size 576 \
  --epochs 16 --batch-size 8 --epoch-samples 16000 \
  --num-workers 6 --channels-last --lr 0.0002 --encoder-lr-scale 0.2 --ema-decay 0.99 \
  --neg-fraction 0.3 --stage2-fraction 0.75 --aug-preset base --stage2-aug-preset lightfreq \
  --num-experts 1 --out "$output" --comet-project aiijc26-slava-stage2-eda-moe --comet-name "$run_name"
