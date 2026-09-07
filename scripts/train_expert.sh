#!/usr/bin/env bash
set -euo pipefail

role="${1:?usage: scripts/train_expert.sh subtle|obvious}"
if [[ "$role" != "subtle" && "$role" != "obvious" ]]; then
  echo "expert role must be subtle or obvious" >&2
  exit 2
fi

python -m aic.train \
  --data /scratch/ws/aaturevich-aic/data_native \
  --mask-data /scratch/ws/aaturevich-aic/data \
  --index /scratch/ws/aaturevich-aic/work/meta/train_full.csv \
  --out "/scratch/ws/aaturevich-aic/runs/slava-moe-v6/${role}" \
  --run-name "slava-moe-v6-${role}" --no-auto-data \
  --encoder tu-maxvit_tiny_tf_512.in1k --encoder-weights imagenet \
  --decoder unet --decoder-channels 64 32 16 8 8 \
  --size 576 --forensic-size 576 --augmentation-size 1024 \
  --no-decoder-attention --no-image-classifier --cls-weight 0 \
  --expert-role "$role" --subtle-max-area 0.12 --obvious-min-area 0.04 \
  --expert-route-area 0.08 \
  --val-route-manifest /scratch/ws/aaturevich-aic/runs/slava-moe-v6/router/calibration_routes.csv \
  --epochs 12 --batch-size 12 --epoch-samples 50000 \
  --lr 2e-4 --encoder-lr-scale 0.2 --weight-decay 0.01 \
  --warmup-ratio 0.05 --lr-schedule cosine --neg-fraction 0.10 \
  --soft-mask --lovasz-weight 0.5 --aux-weight 0.25 --edge-weight 0.2 \
  --aug-preset mild_freq --channels-last
