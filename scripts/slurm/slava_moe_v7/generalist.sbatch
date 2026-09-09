#!/usr/bin/env bash
#SBATCH --job-name=v7-general
#SBATCH --partition=rocky
#SBATCH --account=proj_1889
#SBATCH --qos=students
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/cluster-logs/v7-general-%j.out

set -euo pipefail
workspace=/scratch/ws/aaturevich-aic
code="$workspace/slop-detection"
python_bin="$code/.venv/bin/python"
config=configs/slava_moe_v7/pipeline_hse.yaml
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
cd "$code"
ulimit -n 65536 2>/dev/null || true
test -f "$workspace/runs/slava-moe-v7-scout/init/expert.pth"
test -f "$workspace/runs/slava-moe-v7-scout/manifests/train.csv"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
  "$python_bin" -m aic.scout_moe.launch --config "$config" --stage generalist
