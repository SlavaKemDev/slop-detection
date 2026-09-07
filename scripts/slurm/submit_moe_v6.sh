#!/usr/bin/env bash
set -euo pipefail

code=/scratch/ws/aaturevich-aic/slop-detection
mkdir -p /scratch/ws/aaturevich-aic/cluster-logs
cd "$code"

router_job="$(sbatch --parsable scripts/slurm/moe_v6_router.sbatch)"
experts_job="$(sbatch --parsable --dependency="afterok:$router_job" \
  scripts/slurm/moe_v6_experts.sbatch)"
calibration_job="$(sbatch --parsable --dependency="afterok:$experts_job" \
  scripts/slurm/moe_v6_calibrate.sbatch)"
holdout_job="$(sbatch --parsable --dependency="afterok:$calibration_job" \
  scripts/slurm/moe_v6_holdout.sbatch)"

printf 'router=%s\nexperts=%s\ncalibration=%s\nholdout=%s\n' \
  "$router_job" "$experts_job" "$calibration_job" "$holdout_job"
