#!/usr/bin/env bash
#SBATCH --job-name=v5_day_continuation
#SBATCH --gpus=v100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out
set -euo pipefail
: "${CONTINUATION_ARM:?set CONTINUATION_ARM=combined|wavelet}"
case "$CONTINUATION_ARM" in
  combined|wavelet) ;;
  *) echo "invalid CONTINUATION_ARM=$CONTINUATION_ARM" >&2; exit 2 ;;
esac
cd /scratch/ws/aaturevich-aic/work/v5_day_continuations_20260905_r1
ulimit -n 65536 2>/dev/null || true
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
exec srun --ntasks=1 /scratch/ws/aaturevich-aic/venv/bin/python -u continuation_experiment.py "$CONTINUATION_ARM"
