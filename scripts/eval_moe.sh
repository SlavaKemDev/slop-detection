#!/usr/bin/env bash
set -euo pipefail

python -m aic.eval_moe \
  --data /scratch/ws/aaturevich-aic/data_native \
  --mask-data /scratch/ws/aaturevich-aic/data \
  --index /scratch/ws/aaturevich-aic/work/meta/train_full.csv \
  --router-checkpoint /scratch/ws/aaturevich-aic/runs/slava-moe-v6/router/best.pth \
  --subtle-checkpoint /scratch/ws/aaturevich-aic/runs/slava-moe-v6/subtle/best.pth \
  --obvious-checkpoint /scratch/ws/aaturevich-aic/runs/slava-moe-v6/obvious/best.pth \
  --out /scratch/ws/aaturevich-aic/runs/slava-moe-v6/validation \
  --batch-size 1
