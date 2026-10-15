#!/usr/bin/env bash
#SBATCH --job-name=omp-s2
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out

# Stage2 finetune of a stage1 v5 checkpoint (MaxViT-T + slim UNet @576, 98.6 strict GFLOPs)
# on the team grouped split (split_sha256 c6a0ca64...), 75% stage2 / 25% stage1 sampling.
# Thresholds/checkpoint are chosen on stage2 val with FPR over stage2 src + official
# stage1 negatives. The zero-step validation of INIT is saved as initial_validation.json.
#
# Usage: INIT=<ckpt> RUN=<name> [LR=1e-4] [EPOCHS=8] [SAMPLES=25000] [UNSHUFFLE=1] [EXTRA="..."] sbatch stage2_transfer.sbatch
# UNSHUFFLE=2: encoder gets a 1152 RGB as pixel_unshuffle channels (99.49 strict GFLOPs), canvas 1152.

set -euo pipefail

W=/scratch/ws/aaturevich-aic
PY=$W/venv_s2/bin/python
CODE=$W/work_omp/code
OUTDIR=$W/runs_omp
: "${INIT:?set INIT checkpoint}" "${RUN:?set RUN name}"

cd "$CODE"
echo "узел: $(hostname) init: $INIT run: $RUN"
nvidia-smi --query-gpu=name --format=csv,noheader
ulimit -n 65536 2>/dev/null || true
test -f "$INIT" || { echo "нет донора: $INIT"; exit 1; }
mkdir -p "$OUTDIR/$RUN"

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
  "$PY" -m aic.train \
  --data "multi:$W/data_native,$W/data_stage2" \
  --mask-data "multi:$W/data,$W/data_stage2" \
  --index "$W/work_omp/meta/${INDEX_NAME:-final_index.csv}" \
  --out "$OUTDIR/$RUN" \
  --log-dir "$OUTDIR/logs/$RUN" \
  --run-name "$RUN" \
  --no-auto-data \
  --encoder tu-maxvit_tiny_tf_512.in1k \
  --encoder-weights none \
  --decoder unet \
  --decoder-channels 128 64 32 16 8 \
  --size "${SIZE:-576}" \
  --img-size "${SIZE:-576}" \
  --drop-path 0.1 \
  --forensic-activation abs \
  --no-decoder-attention \
  --classifier-mode encoder \
  --mask-evidence-fraction 0.005 \
  --epochs "${EPOCHS:-8}" \
  --batch-size 12 \
  --lr "${LR:-1e-4}" \
  --encoder-lr-scale 1.0 \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --lr-schedule cosine \
  --num-workers 8 \
  --seed 42 \
  --neg-fraction 0.20 \
  --stage2-fraction "${S2FRAC:-0.75}" \
  --fpr-neg-kinds src_neg,stage1_neg \
  --small-boost 0.0 \
  --input-unshuffle "${UNSHUFFLE:-1}" \
  --augmentation-size "$(( ${UNSHUFFLE:-1} > 1 ? 576 * ${UNSHUFFLE:-1} : 1024 ))" \
  --cls-weight 0.5 \
  --dice-weight 1.0 \
  --bce-weight 1.0 \
  --lovasz-weight 0.5 \
  --aux-weight 0.25 \
  --edge-weight 0.2 \
  --positive-only-mask-loss \
  --negative-area-weight 0.1 \
  --negative-area-target 0.005 \
  --boundary-radius 2 \
  --soft-mask \
  --ema-decay 0.999 \
  --aug-preset mild_freq \
  --channels-last \
  --epoch-samples "${SAMPLES:-25000}" \
  --init-from "$INIT" \
  --init-relaxed \
  --eval-before-train \
  --no-comet ${EXTRA:-}
