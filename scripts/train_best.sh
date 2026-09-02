#!/usr/bin/env bash
# Двухэтапный запуск лучшей конфигурации без привязки к конкретному кластеру.
# В уже созданной SLURM allocation можно задать USE_SRUN=1.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TRAIN_DATA="${TRAIN_DATA:-$REPO_ROOT/data_raw/extracted}"
TRAIN_CSV="${TRAIN_CSV:-$REPO_ROOT/data_index/stage1/train.csv}"
TEST_DATA="${TEST_DATA:-$REPO_ROOT/data_raw/extracted/test_stage1}"
TEST_CSV="${TEST_CSV:-$TEST_DATA/test.csv}"
ARTIFACTS="${ARTIFACTS:-$REPO_ROOT/artifacts}"
WORKERS="${WORKERS:-4}"
ENCODER="${ENCODER:-tu-maxvit_tiny_tf_512.in1k}"

cd "$REPO_ROOT"
[[ -f "$TRAIN_CSV" ]] || {
  echo "не найден $TRAIN_CSV; сначала выполните python -m aic.prepare" >&2
  exit 1
}
[[ -f "$TEST_CSV" ]] || { echo "не найден $TEST_CSV" >&2; exit 1; }
mkdir -p "$ARTIFACTS/runs" "$ARTIFACTS/submissions"

runner=()
if [[ "${USE_SRUN:-0}" == "1" ]]; then
  runner=(srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-$WORKERS}")
fi

base="$ARTIFACTS/runs/maxvit_v2_base"
base_resume=()
[[ -f "$base/last.pth" ]] && base_resume=(--resume "$base/last.pth")
"${runner[@]}" "$PYTHON" -m aic.train \
  --data "$TRAIN_DATA" --index "$TRAIN_CSV" --out "$base" \
  --encoder "$ENCODER" --decoder unet --size 512 \
  --epochs 12 --batch-size "${BATCH_SIZE:-12}" --lr 2e-4 \
  --num-workers "$WORKERS" --epoch-samples 50000 \
  --channels-last --focal "${base_resume[@]}"

final="$ARTIFACTS/runs/maxvit_v2_final"
final_start=(--init-from "$base/best.pth")
[[ -f "$final/last.pth" ]] && final_start=(--resume "$final/last.pth")
"${runner[@]}" "$PYTHON" -m aic.train \
  --data "$TRAIN_DATA" --index "$TRAIN_CSV" --out "$final" \
  --encoder "$ENCODER" --decoder unet --size 512 \
  --epochs 19 --batch-size "${BATCH_SIZE:-12}" --lr 1e-4 \
  --num-workers "$WORKERS" --epoch-samples 50000 \
  --channels-last --focal "${final_start[@]}"

"${runner[@]}" "$PYTHON" -m aic.predict \
  --data "$TEST_DATA" --test-csv "$TEST_CSV" \
  --checkpoint "$final/best.pth" \
  --out "$ARTIFACTS/submissions/final" --path-prefix "" \
  --batch-size "${PREDICT_BATCH_SIZE:-16}" --num-workers "$WORKERS" --zip

echo "готово: $ARTIFACTS/submissions/final.zip"
