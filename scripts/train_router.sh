#!/usr/bin/env bash
set -euo pipefail

python -m aic.train_router \
  --data /scratch/ws/aaturevich-aic/data_native \
  --mask-data /scratch/ws/aaturevich-aic/data \
  --index /scratch/ws/aaturevich-aic/work/meta/train_full.csv \
  --out /scratch/ws/aaturevich-aic/runs/slava-moe-v6/router \
  --image-size 576 --router-size 352 --augmentation-size 1024 \
  --subtle-threshold 0.08 --epochs 12 --batch-size 64 \
  --epoch-samples 60000 --lr 3e-4 --aug-preset mild_freq
