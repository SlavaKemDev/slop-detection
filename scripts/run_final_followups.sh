#!/usr/bin/env bash
# Sequential GPU work after the already-running lightfreq and MoE comparisons.
set -euo pipefail
cd "$(dirname "$0")/.."
trap 'result=$?; echo "$result" > /workspace/fusion-final.exit' EXIT
while [[ ! -f /workspace/posthoc-final.exit ]]; do sleep 10; done
[[ "$(cat /workspace/posthoc-final.exit)" == 0 ]]

for model in b4-768-moe b4-768-moe-warm; do
  bash scripts/prepare_final_submission.sh "/workspace/final-runs/$model-posthoc/rgb_calibrated" "$model-rgb_calibrated"
done
echo 0 > /workspace/calibrated-submissions.exit

runs=/workspace/final-runs
bash scripts/run_comet.sh scripts/evaluate_single_soup.py \
  --checkpoint-a "$runs/b4-768-single-warm/best.pth" \
  --checkpoint-b "$runs/b4-768-single-warm-officialneg/best.pth" \
  --index /workspace/final-data/index.csv --data /workspace/final-data --out "$runs/b4-warm-soup05"
bash scripts/prepare_final_submission.sh "$runs/b4-warm-soup05" b4-warm-soup05

calibrate() {
  local model=$1
  bash scripts/run_comet.sh scripts/evaluate_final_thresholds.py \
    --checkpoint "$runs/$model/best.pth" --index /workspace/final-data/index.csv \
    --data /workspace/final-data --out "$runs/$model-threshold-tail"
  bash scripts/prepare_final_submission.sh "$runs/$model-threshold-tail" "$model-threshold-tail"
}
for model in b4-768-single b4-768-single-warm b4-768-single-warm-officialneg b4-768-single-lightfreq b4-warm-soup05; do
  calibrate "$model"
done

bash scripts/train_final_maxvit_fusion.sh
bash scripts/prepare_final_submission.sh "$runs/maxvit-576-fusion-posdice" maxvit-576-fusion-posdice
calibrate maxvit-576-fusion-posdice
