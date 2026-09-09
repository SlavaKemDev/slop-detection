#!/usr/bin/env bash
#SBATCH --job-name=v7-budget
#SBATCH --partition=rocky
#SBATCH --account=proj_1889
#SBATCH --qos=students
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/cluster-logs/v7-budget-%j.out

set -euo pipefail
workspace=/scratch/ws/aaturevich-aic
code="$workspace/slop-detection"
python_bin="$code/.venv/bin/python"
cd "$code"
"$python_bin" -m aic.scout_moe.launch \
  --config configs/slava_moe_v7/pipeline_hse.yaml --stage budget
