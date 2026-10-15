#!/usr/bin/env bash
# Finish only the current MaxViT run; the previous queue is managed separately.
set -euo pipefail
cd "$(dirname "$0")/.."
exit_file=${FINAL_PRIORITY_EXIT:-/workspace/maxvit-priority.exit}
trap 'result=$?; echo "$result" > "$exit_file"' EXIT
[[ $# == 1 && "$1" =~ ^[1-9][0-9]*$ ]] || {
  echo 'Usage: bash scripts/finish_final_maxvit.sh <train PID>' >&2; exit 1;
}
train_pid=$1
while true; do
  if state=$(ps -p "$train_pid" -o stat=); then
    state=${state//[[:space:]]/}
    case "$state" in
      Z*|X*) break ;;  # A stopped parent may leave the finished child as a zombie.
      '') echo 'Cannot inspect the training process state.' >&2; exit 1 ;;
      *) sleep 10 ;;
    esac
  else
    if kill -0 "$train_pid" 2>/dev/null; then
      echo 'Cannot inspect a still-live training process.' >&2; exit 1
    fi
    break
  fi
done
runs=${FINAL_RUN_DIR:-/workspace/final-runs}
data=${FINAL_DATA_DIR:-/workspace/final-data}
submissions=${FINAL_SUBMISSION_DIR:-/workspace/submissions}
name=maxvit-576-fusion-posdice
run="$runs/$name"
tail="$run-threshold-tail"
[[ ! -e "$tail" ]] || { echo 'Preserve existing threshold output.' >&2; exit 1; }
for output in "$submissions/$name" "$submissions/$name-threshold-tail"; do
  for suffix in '' .zip .validation.json .zip.comet.json .predict.log .comet.log; do
    [[ ! -e "$output$suffix" ]] || { echo 'Preserve existing submission output.' >&2; exit 1; }
  done
done
python - "$run" "$data/index.csv" <<'PY'
import hashlib, json, math, sys
from pathlib import Path
run, index = map(Path, sys.argv[1:])
config = json.loads((run / 'config.json').read_text())
history = json.loads((run / 'history.json').read_text())
best = json.loads((run / 'best.json').read_text())
split = json.loads((run / 'split.json').read_text())
expected = '2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329'
if (config.get('epochs') != 16 or [r['epoch'] for r in history] != list(range(1, 17))
        or not all(math.isfinite(r['aic']) for r in history)
        or best['aic'] != max(r['aic'] for r in history)):
    raise ValueError('Require all 16 contiguous epochs and the actual best validation AIC')
if split.get('manifest_sha256') != expected or hashlib.sha256(index.read_bytes()).hexdigest() != expected:
    raise ValueError('Require the unchanged frozen final manifest')
PY
bash scripts/prepare_final_submission.sh "$run" "$name"
bash scripts/run_comet.sh scripts/evaluate_final_thresholds.py \
  --checkpoint "$run/best.pth" --index "$data/index.csv" --data "$data" --out "$tail"
bash scripts/prepare_final_submission.sh "$tail" "$name-threshold-tail"
