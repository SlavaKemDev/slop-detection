#!/usr/bin/env bash
# Fixed, sequential GPU experiments; every completed model gets a validated ZIP.
set -euo pipefail
cd "$(dirname "$0")/.."
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
log_dir=${FINAL_LOG_DIR:-/workspace/final-night}
mkdir -p "$log_dir"
[[ ! -e "$log_dir/current" ]] || { echo 'Preserve existing overnight run.' >&2; exit 1; }
trap 'echo $? > "$log_dir/exit"' EXIT
run() {
  echo "$1" > "$log_dir/current"
  echo "$(date -u +%FT%TZ) starting $1"
  local name=$1; shift
  "$@" > "$log_dir/$name.log" 2>&1
  echo "$(date -u +%FT%TZ) completed $name"
}
run native-val-audit bash scripts/run_comet.sh scripts/audit_validation_inference.py \
  --checkpoint "$run_dir/b4-768-single/best.pth" --index /workspace/final-data/index.csv \
  --data /workspace/final-data --out "$run_dir/baseline-inference-audit"
run moe-resume bash scripts/resume_final_moe.sh
run moe-submission bash scripts/prepare_final_submission.sh "$run_dir/b4-768-moe" b4-768-moe
run single-warm bash scripts/train_final_warm_moe.sh 1
run single-warm-submission bash scripts/prepare_final_submission.sh "$run_dir/b4-768-single-warm" b4-768-single-warm
run moe-warm bash scripts/train_final_warm_moe.sh 2
run moe-warm-submission bash scripts/prepare_final_submission.sh "$run_dir/b4-768-moe-warm" b4-768-moe-warm
run officialneg-warm bash scripts/train_final_warm_officialneg.sh
run officialneg-submission bash scripts/prepare_final_submission.sh "$run_dir/b4-768-single-warm-officialneg" b4-768-single-warm-officialneg
run single-lightfreq bash scripts/train_final_lightfreq.sh 1
run lightfreq-submission bash scripts/prepare_final_submission.sh "$run_dir/b4-768-single-lightfreq" b4-768-single-lightfreq
for model in b4-768-moe b4-768-moe-warm; do
  comparison="$run_dir/$model-posthoc"
  run "$model-posthoc" bash scripts/run_comet.sh scripts/evaluate_final_experts.py \
    --checkpoint "$run_dir/$model/best.pth" --index /workspace/final-data/index.csv \
    --data /workspace/final-data --out "$comparison" --baseline-result "$run_dir/b4-768-single/best.json" --export-all
  for policy in rgb_hard head0 head1 soup05 rgb_calibrated; do
    run "$model-$policy-submission" bash scripts/prepare_final_submission.sh "$comparison/$policy" "$model-$policy"
  done
done
echo complete > "$log_dir/current"
