#!/usr/bin/env bash
#SBATCH --job-name=moe-v6-train
#SBATCH --partition=rocky
#SBATCH --account=proj_1889
#SBATCH --qos=students
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/cluster-logs/moe-v6-train-%j.out

set -euo pipefail

workspace=/scratch/ws/aaturevich-aic
code="$workspace/slop-detection"
python_bin="$code/.venv/bin/python"

unset COMET_API_KEY COMET_WORKSPACE HF_WRITE_TOKEN
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1

cd "$code"
ulimit -n 65536 2>/dev/null || true
test -x "$python_bin"
test -f "$workspace/work/meta/train_full.csv"
test -d "$workspace/data_native/stage1/train/img"
test -d "$workspace/data/stage1/train/mask"

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
  "$python_bin" -m aic.launch --config configs/moe_v6_hse.yaml --stage train
