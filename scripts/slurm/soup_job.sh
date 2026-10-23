#!/usr/bin/env bash
#SBATCH --partition=test
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:29:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out
# Self-contained (no long-lived driver; the login-node driver and a cpu-partition driver job were both
# killed from outside): strip the finished member arms to args+EMA, build a uniform soup of A448 (best.pth)
# and B384 (last.pth), then stage2 val eval + no-gate test zip + --fit-1024 proxy.
# Usage: sbatch --job-name=omp-soup-<name> [--dependency=afterok:...] scripts/slurm/soup_job.sh <name> <arm>...
set -euo pipefail
W=/scratch/ws/aaturevich-aic
R=$W/runs_omp
O=$W/work_omp/evals
PY=$W/venv_s2/bin/python
n=$1; shift
cd $W/work_omp/code
As=() Bs=()
for m in "$@"; do
  rm -f $R/roiA448_$m/last.pth $R/roiB384_$m/best.pth
  $PY $W/work_omp/strip_ckpt.py $R/roiA448_$m/best.pth $R/roiB384_$m/last.pth
  As+=($R/roiA448_$m/best.pth); Bs+=($R/roiB384_$m/last.pth)
done
mkdir -p $R/$n
$PY scripts/soup.py --out $R/$n/A.pth "${As[@]}"
$PY scripts/soup.py --out $R/$n/B.pth "${Bs[@]}"
$PY scripts/eval_roi.py --a $R/$n/A.pth --b $R/$n/B.pth --out $O/$n.json
POLICY_JSON=$O/$n.json POLICY=roi_gateA_nogate NAME=roi_${n}_nogate bash scripts/slurm/predict_roi.sbatch
rm -rf $W/submissions_omp/roi_${n}_nogate
$PY scripts/eval_roi.py --fit-1024 --a $R/$n/A.pth --b $R/$n/B.pth --out $O/fit_$n.json
$PY -c "import json; g = json.load(open('$O/$n.json'))['roi_gateA_nogate']; f = json.load(open('$O/fit_$n.json'))['roi_gateA_nogate']; print('SOUP_RESULT $n ($# members): val %.4f  fit %.4f  dice %.4f  fpr %.4f  lt1 %.3f' % (g['aic'], f['aic'], g['dice'], g['fpr'], g['dice_lt_1pct']))"
lfs quota -h -u aaturevich /scratch | tail -1
