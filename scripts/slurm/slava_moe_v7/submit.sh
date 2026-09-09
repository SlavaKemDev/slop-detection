#!/usr/bin/env bash
set -euo pipefail

code=/scratch/ws/aaturevich-aic/slop-detection
mkdir -p /scratch/ws/aaturevich-aic/cluster-logs
cd "$code"

budget_job="$(sbatch --parsable scripts/slurm/slava_moe_v7/budget.sbatch)"
extract_job="$(sbatch --parsable --dependency="afterok:$budget_job" \
  scripts/slurm/slava_moe_v7/extract.sbatch)"
scout_job="$(sbatch --parsable --dependency="afterok:$budget_job" \
  scripts/slurm/slava_moe_v7/scout.sbatch)"
routes_job="$(sbatch --parsable --dependency="afterok:$scout_job" \
  scripts/slurm/slava_moe_v7/routes.sbatch)"
dependency="afterok:$extract_job:$routes_job"
generalist_job="$(sbatch --parsable --dependency="$dependency" \
  scripts/slurm/slava_moe_v7/generalist.sbatch)"
small_job="$(sbatch --parsable --dependency="$dependency" \
  scripts/slurm/slava_moe_v7/small.sbatch)"

printf 'budget=%s\nextract=%s\nscout=%s\nroutes=%s\ngeneralist=%s\nsmall=%s\n' \
  "$budget_job" "$extract_job" "$scout_job" "$routes_job" "$generalist_job" "$small_job"
