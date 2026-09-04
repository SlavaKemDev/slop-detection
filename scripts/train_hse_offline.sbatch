#!/usr/bin/env bash
#SBATCH --job-name=combined-maxvit
#SBATCH --partition=rocky
#SBATCH --account=proj_1889
#SBATCH --qos=students
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/slop-detection/cluster-logs/train-%j.out

# HSE cHARISMa: RealMemory=1M, поэтому --mem использовать нельзя.
set -euo pipefail

WORKSPACE=/scratch/ws/aaturevich-aic
CODE="$WORKSPACE/slop-detection"
PYTHON="$CODE/.venv/bin/python"
IMAGE_DATA="$WORKSPACE/data_q98"
MASK_DATA="$WORKSPACE/data"
TRAIN_INDEX="$WORKSPACE/work/meta/train_full.csv"
WARM_START="$CODE/checkpoints/pretrained/tiom4eg-sota.pth"
RUN_ROOT="$CODE/checkpoints/maxvit576-combined"
LOG_ROOT="$CODE/logs/maxvit576-combined"

cd "$CODE"
ulimit -n 65536 2>/dev/null || true

# Compute nodes считаем полностью offline. Даже случайная попытка скачать
# pretrained weights должна завершиться локальной ошибкой, а не зависанием.
unset COMET_API_KEY COMET_WORKSPACE HF_WRITE_TOKEN
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1

for required in "$PYTHON" "$TRAIN_INDEX" "$WARM_START"; do
  test -f "$required" || { echo "не найден обязательный файл: $required" >&2; exit 1; }
done
test -d "$IMAGE_DATA/stage1/train/img" || { echo "не найден train img" >&2; exit 1; }
test -d "$MASK_DATA/stage1/train/mask" || { echo "не найден train mask" >&2; exit 1; }
mkdir -p "$RUN_ROOT/base" "$RUN_ROOT/lovasz-finetune" \
         "$LOG_ROOT/base" "$LOG_ROOT/lovasz-finetune"

COMMON=(
  --data "$IMAGE_DATA"
  --mask-data "$MASK_DATA"
  --index "$TRAIN_INDEX"
  --encoder tu-maxvit_tiny_tf_512.in1k
  --encoder-weights none
  --decoder unet
  --decoder-channels 128 64 32 16 8
  --size 576
  --img-size 576
  --no-decoder-attention
  --forensic-activation abs
  --classifier-mode encoder
  --mask-evidence-fraction 0.005
  --channels-last
  --batch-size 12
  --num-workers 8
  --epoch-samples 50000
  --seed 42
  --weight-decay 0.01
  --neg-fraction 0.10
  --aug-preset mild_freq
  --soft-mask
  --bce-weight 1.0
  --dice-weight 1.0
  --lovasz-weight 0.5
  --cls-weight 0.5
  --aux-weight 0.25
  --edge-weight 0.2
  --positive-only-mask-loss
  --negative-area-weight 0.1
  --negative-area-target 0.005
  --boundary-radius 2
  --val-ratio 0.06
  --no-comet
)

BASE_START=(--init-from "$WARM_START" --init-relaxed)
if test -f "$RUN_ROOT/base/last.pth"; then
  BASE_START=(--resume "$RUN_ROOT/base/last.pth")
fi

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
  "$PYTHON" -m aic.train "${COMMON[@]}" \
  --out "$RUN_ROOT/base" \
  --log-dir "$LOG_ROOT/base" \
  --run-name maxvit576-combined-base \
  --epochs 12 \
  --lr 0.0002 \
  --encoder-lr-scale 0.2 \
  --warmup-ratio 0.05 \
  --lr-schedule cosine \
  "${BASE_START[@]}"

FINAL_START=(--init-from "$RUN_ROOT/base/best.pth")
if test -f "$RUN_ROOT/lovasz-finetune/last.pth"; then
  FINAL_START=(--resume "$RUN_ROOT/lovasz-finetune/last.pth")
fi

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
  "$PYTHON" -m aic.train "${COMMON[@]}" \
  --out "$RUN_ROOT/lovasz-finetune" \
  --log-dir "$LOG_ROOT/lovasz-finetune" \
  --run-name maxvit576-combined-lovasz-finetune \
  --epochs 4 \
  --lr 0.00002 \
  --encoder-lr-scale 0.5 \
  --warmup-ratio 0.0 \
  --lr-schedule constant \
  "${FINAL_START[@]}"
