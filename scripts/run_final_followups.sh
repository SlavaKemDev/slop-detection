#!/usr/bin/env bash
# Sequential GPU experiments after the already-running lightfreq training.
set -euo pipefail
cd "$(dirname "$0")/.."
trap 'result=$?; echo "$result" > /workspace/fusion-final.exit' EXIT
while [[ ! -f /workspace/lightfreq-single.exit ]]; do sleep 10; done
[[ "$(cat /workspace/lightfreq-single.exit)" == 0 ]]
runs=/workspace/final-runs
calibrate() {
  local model=$1
  bash scripts/run_comet.sh scripts/evaluate_final_thresholds.py \
    --checkpoint "$runs/$model/best.pth" --index /workspace/final-data/index.csv \
    --data /workspace/final-data --out "$runs/$model-threshold-tail"
  bash scripts/prepare_final_submission.sh "$runs/$model-threshold-tail" "$model-threshold-tail"
}
calibrate b4-768-single-warm
bash scripts/run_comet.sh scripts/evaluate_final_resolution.py \
  --checkpoint "$runs/b4-768-single-warm/best.pth" --index /workspace/final-data/index.csv \
  --data /workspace/final-data --out "$runs/b4-768-single-warm-resolution832"
bash scripts/prepare_final_submission.sh "$runs/b4-768-single-warm-resolution832" b4-768-single-warm-resolution832

bash scripts/run_comet.sh scripts/evaluate_final_roi.py \
  --checkpoint "$runs/b4-768-single-warm/best.pth" --index /workspace/final-data/index.csv \
  --data /workspace/final-data --out "$runs/b4-768-single-warm-roi448-640"
bash scripts/prepare_final_submission.sh "$runs/b4-768-single-warm-roi448-640" b4-768-single-warm-roi448-640

bash scripts/train_final_maxvit_fusion.sh
bash scripts/prepare_final_submission.sh "$runs/maxvit-576-fusion-posdice" maxvit-576-fusion-posdice
calibrate maxvit-576-fusion-posdice

bash scripts/run_comet.sh scripts/evaluate_single_soup.py \
  --checkpoint-a "$runs/b4-768-single-warm/best.pth" \
  --checkpoint-b "$runs/b4-768-single-warm-officialneg/best.pth" \
  --index /workspace/final-data/index.csv --data /workspace/final-data --out "$runs/b4-warm-soup05"
bash scripts/prepare_final_submission.sh "$runs/b4-warm-soup05" b4-warm-soup05
calibrate b4-warm-soup05

for model in b4-768-moe b4-768-moe-warm; do
  comparison="$runs/$model-posthoc"
  bash scripts/run_comet.sh scripts/evaluate_final_experts.py --checkpoint "$runs/$model/best.pth" \
    --index /workspace/final-data/index.csv --data /workspace/final-data --out "$comparison" \
    --baseline-result "$runs/b4-768-single-warm/best.json" --export-all
  for policy in rgb_hard head0 head1 soup05 rgb_calibrated; do
    bash scripts/prepare_final_submission.sh "$comparison/$policy" "$model-$policy"
  done
done
echo 0 > /workspace/posthoc-final.exit
for model in b4-768-single b4-768-single-warm-officialneg b4-768-single-lightfreq; do
  calibrate "$model"
done
