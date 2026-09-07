#!/usr/bin/env bash
set -euo pipefail

code=/scratch/ws/aaturevich-aic/slop-detection
mkdir -p /scratch/ws/aaturevich-aic/cluster-logs
cd "$code"

train_job="$(sbatch --parsable scripts/slurm/moe_v6_train.sbatch)"
calibration_job="$(sbatch --parsable --dependency="afterok:$train_job" \
  scripts/slurm/moe_v6_calibrate.sbatch)"
holdout_job="$(sbatch --parsable --dependency="afterok:$calibration_job" \
  scripts/slurm/moe_v6_holdout.sbatch)"

printf 'train=%s\ncalibration=%s\nholdout=%s\n' \
  "$train_job" "$calibration_job" "$holdout_job"
