#!/usr/bin/env bash
#SBATCH --job-name=v7-extract
#SBATCH --partition=rocky
#SBATCH --account=proj_1889
#SBATCH --qos=students
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/cluster-logs/v7-extract-%j.out

set -euo pipefail
workspace=/scratch/ws/aaturevich-aic
code="$workspace/slop-detection"
python_bin="$code/.venv/bin/python"
config=configs/slava_moe_v7/pipeline_hse.yaml
cd "$code"
test -x "$python_bin"
test -f "$workspace/runs/slava-moe-v6/best.pth"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
  "$python_bin" -m aic.scout_moe.launch --config "$config" --stage extract
