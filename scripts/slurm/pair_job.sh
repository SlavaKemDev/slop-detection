#!/usr/bin/env bash
#SBATCH --partition=test
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:29:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out
# Evaluate one ROI pair (A checkpoint + B checkpoint) end to end, no long-lived driver needed:
# strip both to args+EMA (a training output's sibling best.pth is dropped when last.pth is used),
# stage2 val thresholds -> no-gate test zip (+ latency) -> test-like --fit-1024 proxy.
# Usage: sbatch --job-name=omp-pair-<name> [--dependency=afterok:...] scripts/slurm/pair_job.sh <name> <A.pth> <B.pth>
set -euo pipefail
W=/scratch/ws/aaturevich-aic
O=$W/work_omp/evals
PY=$W/venv_s2/bin/python
n=$1 a=$2 b=$3
cd $W/work_omp/code
for f in "$a" "$b"; do
  [ "$(basename "$f")" = last.pth ] && rm -f "$(dirname "$f")/best.pth"
  $PY scripts/strip_ckpt.py "$f"
done
$PY scripts/eval_roi.py --a "$a" --b "$b" --out $O/$n.json
POLICY_JSON=$O/$n.json POLICY=roi_gateA_nogate NAME=roi_${n}_nogate bash scripts/slurm/predict_roi.sbatch
rm -rf $W/submissions_omp/roi_${n}_nogate
$PY scripts/eval_roi.py --fit-1024 --a "$a" --b "$b" --out $O/fit_$n.json
$PY -c "import json; g = json.load(open('$O/$n.json'))['roi_gateA_nogate']; f = json.load(open('$O/fit_$n.json'))['roi_gateA_nogate']; print('PAIR_RESULT $n: val %.4f (t %.2f/%.2f)  fit %.4f (fpr %.4f)  dice %.4f  fpr %.4f  lt1 %.3f' % (g['aic'], g['mask_t'], g['mask_t_out'], f['aic'], f['fpr'], g['dice'], g['fpr'], g['dice_lt_1pct']))"
lfs quota -h -u aaturevich /scratch | tail -1
