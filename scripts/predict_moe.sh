#!/usr/bin/env bash
set -euo pipefail

python -m aic.predict_moe \
  --data "${TEST_DATA:?set TEST_DATA}" \
  --test-csv "${TEST_CSV:?set TEST_CSV}" \
  --checkpoint /scratch/ws/aaturevich-aic/runs/slava-moe-v6/best.pth \
  --deployment-config /scratch/ws/aaturevich-aic/runs/slava-moe-v6/calibration/deployment.json \
  --out /scratch/ws/aaturevich-aic/submissions/slava-moe-v6 \
  --batch-size 1 --zip
