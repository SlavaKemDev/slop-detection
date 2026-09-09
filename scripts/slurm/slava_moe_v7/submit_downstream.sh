#!/usr/bin/env bash
set -euo pipefail

workspace=/scratch/ws/aaturevich-aic
code="$workspace/slop-detection"
run_root="$workspace/runs/slava-moe-v7-scout"
mkdir -p "$workspace/cluster-logs"
cd "$code"

test -f "$run_root/scout/best.pth"
test -f "$run_root/init/expert.pth"

routes_job="$(sbatch --parsable scripts/slurm/slava_moe_v7/routes.sbatch)"
generalist_job="$(sbatch --parsable --dependency="afterok:$routes_job" \
  scripts/slurm/slava_moe_v7/generalist.sbatch)"
small_job="$(sbatch --parsable --dependency="afterok:$routes_job" \
  scripts/slurm/slava_moe_v7/small.sbatch)"

printf 'routes=%s\ngeneralist=%s\nsmall=%s\n' \
  "$routes_job" "$generalist_job" "$small_job"
