#!/usr/bin/env bash
#SBATCH --job-name=v7-routes
#SBATCH --partition=rocky
#SBATCH --account=proj_1889
#SBATCH --qos=students
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/cluster-logs/v7-routes-%j.out

set -euo pipefail
workspace=/scratch/ws/aaturevich-aic
code="$workspace/slop-detection"
python_bin="$code/.venv/bin/python"
config=configs/slava_moe_v7/pipeline_hse.yaml
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
cd "$code"
test -f "$workspace/runs/slava-moe-v7-scout/scout/best.pth"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
  "$python_bin" -m aic.scout_moe.launch --config "$config" --stage routes
