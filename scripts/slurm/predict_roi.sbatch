#!/usr/bin/env bash
#SBATCH --job-name=omp-roi-pred
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out

# Stage2 test inference of the two-pass ROI pipeline with the policy chosen on stage2 val
# (work_omp/eval_roi.py JSON), then a format check of the zip against the official template.
# Usage: A=<ckpt> B=<ckpt> POLICY_JSON=<json> POLICY=roi_gateA NAME=<out name> sbatch predict_roi.sbatch

set -euo pipefail
W=/scratch/ws/aaturevich-aic
PY=$W/venv_s2/bin/python
TEST=$W/data_stage2/test_stage2
OUT=$W/submissions_omp/$NAME
: "${A:?}" "${B:?}" "${POLICY_JSON:?}" "${POLICY:?}" "${NAME:?}"
cd "$W/work_omp/code"
nvidia-smi --query-gpu=name --format=csv,noheader
"$PY" -m aic.predict_roi --a "$A" --b "$B" --policy-json "$POLICY_JSON" --policy "$POLICY" \
  --data "$TEST" --test-csv "$TEST/test.csv" --out "$OUT" --zip
"$PY" - "$OUT.zip" "$TEST" <<'EOF'
import io, sys, zipfile
import numpy as np, pandas as pd
from PIL import Image
zpath, test = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zpath)
sub = pd.read_csv(io.BytesIO(z.read("submission.csv")))
tmpl = pd.read_csv(f"{test}/submission.csv")
assert sub.columns.tolist() == ["img_path", "prediction_path"]
assert sub.img_path.tolist() == tmpl.img_path.tolist() and sub.prediction_path.tolist() == tmpl.prediction_path.tolist()
bad, area = 0, []
for ip, pp in zip(sub.img_path, sub.prediction_path):
    m = Image.open(io.BytesIO(z.read(pp)))
    with Image.open(f"{test}/{ip}") as im:
        size = im.size
    a = np.asarray(m)
    bad += (m.mode != "L") or (m.size != size) or not set(np.unique(a)) <= {0, 255}
    area.append((a > 0).mean())
area = np.array(area)
print(f"format ok, bad masks {bad}; frames with mask >=1%: {(area >= 0.01).mean():.3f}, empty: {(area == 0).mean():.3f}")
assert bad == 0
EOF
