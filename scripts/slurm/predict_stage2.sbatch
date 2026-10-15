#!/usr/bin/env bash
#SBATCH --job-name=omp-s2-pred
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out

# Stage2 test inference with validation-tuned thresholds stored in each checkpoint.
# Writes $OUTDIR/<run>/{submission.csv,predictions/} and $OUTDIR/<run>.zip per RUNS entry.
# Usage: RUNS="s2_light2_lr1e4 s2_generalist_lr1e4" sbatch predict_stage2.sbatch

set -euo pipefail

W=/scratch/ws/aaturevich-aic
PY=$W/venv_s2/bin/python
OUTDIR=$W/submissions_omp
TEST=$W/data_stage2/test_stage2
: "${RUNS:?set RUNS (run dirs under runs_omp)}"

cd "$W/work_omp/code"
echo "узел: $(hostname)"
nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p "$OUTDIR"
for run in $RUNS; do
  echo "== $run"
  srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
    "$PY" -m aic.predict --data "$TEST" --test-csv "$TEST/test.csv" --path-prefix "" \
    --checkpoint "$W/runs_omp/$run/best.pth" --out "$OUTDIR/$run" --num-workers 8 --zip
  # Share of test frames whose mask covers >=1% (would count as a false alarm on a clean frame)
  "$PY" -c "
import sys, numpy as np, pandas as pd
from PIL import Image
d = '$OUTDIR/$run'
a = np.array([(np.asarray(Image.open(f'{d}/{p}')) > 0).mean() for p in pd.read_csv(f'{d}/submission.csv').prediction_path])
print(f'area>=1%: {(a >= 0.01).mean():.3f}  empty: {(a == 0).mean():.3f}  median area of non-empty: {np.median(a[a > 0]):.4f}')
"
done
