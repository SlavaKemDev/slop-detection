#!/usr/bin/env bash
set -euo pipefail

python -m aic.predict_moe \
  --data "${TEST_DATA:?set TEST_DATA}" \
  --test-csv "${TEST_CSV:?set TEST_CSV}" \
  --router-checkpoint /scratch/ws/aaturevich-aic/runs/slava-moe-v6/router/best.pth \
  --subtle-checkpoint /scratch/ws/aaturevich-aic/runs/slava-moe-v6/subtle/best.pth \
  --obvious-checkpoint /scratch/ws/aaturevich-aic/runs/slava-moe-v6/obvious/best.pth \
  --deployment-config /scratch/ws/aaturevich-aic/runs/slava-moe-v6/calibration/deployment.json \
  --out /scratch/ws/aaturevich-aic/submissions/slava-moe-v6 \
  --batch-size 1 --zip
