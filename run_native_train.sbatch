#!/usr/bin/env bash
#SBATCH --job-name=v5_native_train
#SBATCH --gpus=v100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out
set -euo pipefail
: "${NATIVE_ARM:?set NATIVE_ARM=forensic576|forensic1024|wavelet}"
cd /scratch/ws/aaturevich-aic/work/v5_native_forensic_20260905
ulimit -n 65536 2>/dev/null || true
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
exec srun --ntasks=1 /scratch/ws/aaturevich-aic/venv/bin/python -u native_experiment.py "$NATIVE_ARM"
