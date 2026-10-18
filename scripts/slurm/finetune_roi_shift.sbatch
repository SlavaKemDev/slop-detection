#!/usr/bin/env bash
#SBATCH --job-name=roi-shift-ft
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out
set -euo pipefail
# HSE disables memory accounting (nodes advertise 1 MB); use the partition default.
: "${RUN:?set a fresh RUN name}"
W=/scratch/ws/aaturevich-aic
PY="$W/venv_s2/bin/python"
cd "${SLURM_SUBMIT_DIR:?submit from the committed Git checkout}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 TIMM_FUSED_ATTN=0
echo "Git $(git rev-parse HEAD) job=$SLURM_JOB_ID node=$(hostname)"
srun "$PY" scripts/smoke_shift_gpu.py --checkpoint "$W/runs_omp/soup_sel/B.pth"
if [[ "${RESUME:-0}" == 1 ]]; then
  srun "$PY" scripts/finetune_roi_shift.py --workspace "$W" --run "$RUN" --resume
else
  srun "$PY" scripts/finetune_roi_shift.py --workspace "$W" --run "$RUN"
fi
