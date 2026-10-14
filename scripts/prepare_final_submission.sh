#!/usr/bin/env bash
# Freeze saved validation choices, then export and verify every test prediction.
set -euo pipefail
cd "$(dirname "$0")/.."
run_dir=${1:?Usage: bash scripts/prepare_final_submission.sh <completed run directory> <submission name>}
name=${2:?Submission name required}
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Use a plain submission name.' >&2; exit 1; }
test_archive=${FINAL_TEST_ARCHIVE:-/workspace/test_stage2.zip}
test_csv=${FINAL_TEST_CSV:-/workspace/test.csv}
submission_root=${FINAL_SUBMISSION_DIR:-/workspace/submissions}
output="$submission_root/$name"
[[ -f "$run_dir/best.pth" && -f "$run_dir/comet.json" && -f "$test_archive" && -f "$test_csv" ]] || {
  echo 'Completed checkpoint, Comet identity and existing final test data required.' >&2; exit 1;
}
[[ ! -e "$output" && ! -e "$output.zip" ]] || { echo 'Preserve existing predictions.' >&2; exit 1; }
mkdir -p "$submission_root"
python -m aic.predict --data "$test_archive" --test-csv "$test_csv" --path-prefix test_stage2/ \
  --checkpoint "$run_dir/best.pth" --batch-size 1 --num-workers 4 --out "$output" --zip > "$output.predict.log" 2>&1
python scripts/validate_final_submission.py --submission "$output.zip" --test-csv "$test_csv" \
  --data "$test_archive" --path-prefix test_stage2/ > "$output.validation.json"
bash scripts/run_comet.sh scripts/log_final_submission.py --run-dir "$run_dir" \
  --submission "$output.zip" --validation "$output.validation.json" > "$output.comet.log" 2>&1
echo "Verified submission: $output.zip"
