#!/usr/bin/env bash
#SBATCH --job-name=omp-roi-pred
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out

# Stage2 test inference of the ROI pipeline exactly as validated (checkpoints, sizes, selection,
# fusion, thresholds from the scripts/eval_roi.py JSON), then a format check against the template.
# Run from a clean, committed repository root.
# Usage: POLICY_JSON=<json> POLICY=roi_gateA NAME=<out name> sbatch scripts/slurm/predict_roi.sbatch

set -euo pipefail
W=/scratch/ws/aaturevich-aic
PY=$W/venv_s2/bin/python
TEST=$W/data_stage2/test_stage2
: "${POLICY_JSON:?}" "${POLICY:?}" "${NAME:?}"
[[ "$NAME" != */* && "$NAME" != . && "$NAME" != .. ]]
OUT=$W/submissions_omp/$NAME
if [[ -e "$OUT" || -e "$OUT.zip" || -e "$OUT.manifest.json" ]]; then
  echo "Refusing to overwrite $OUT" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR:?submit from the committed repository root}"
export TMPDIR="/tmp/roi-submit-${SLURM_JOB_ID:?}"
mkdir -p "$TMPDIR"
if ! command -v git >/dev/null; then
  export PATH="/opt/software_easybuild/software/git/2.36.0-GCCcore-11.3.0-nodocs/bin:$PATH"
fi
git diff --exit-code
git diff --cached --exit-code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
# Training disables fused attention for deterministic backward; submission uses the original forward.
export TIMM_FUSED_ATTN=1
nvidia-smi --query-gpu=name --format=csv,noheader
"$PY" - "$POLICY_JSON" "$TEST" "$OUT" <<'EOF'
import csv, hashlib, importlib.metadata, json, os, platform, subprocess, sys
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

policy_path, test, out = map(Path, sys.argv[1:])
policy = json.loads(policy_path.read_text())
rows = list(csv.DictReader((test / "test.csv").open()))
assert rows and len({Path(r["img_path"]).stem for r in rows}) == len(rows), "duplicate mask names"
assert all((test / r["img_path"]).is_file() for r in rows), "missing test image"
weights = [policy["config"]["a"], *policy["config"]["b"]]
hashes = {p: sha256(p) for p in weights}
if "checkpoint_sha256" in policy:
    assert hashes == policy["checkpoint_sha256"], "checkpoint contents changed"
test_sha = sha256(test / "test.csv")
if "test_csv_sha256" in policy:
    assert test_sha == policy["test_csv_sha256"], "test list changed"
packages = json.loads(subprocess.check_output([sys.executable, "-m", "pip", "list", "--format=json"]))
if "runtime_versions" in policy:
    runtime = json.loads(Path(policy["runtime_versions"]).read_text())
    assert platform.python_version() == runtime["python"], "Python version changed"
    assert all(importlib.metadata.version(k) == v for k, v in runtime["packages"].items()), "runtime changed"
manifest = {"code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "policy": policy, "policy_name": os.environ["POLICY"],
            "checkpoint_sha256": hashes, "test_csv_sha256": test_sha,
            "test_rows": len(rows), "python": platform.python_version(), "packages": packages,
            "cuda_graphs": True, "fused_attention": True}
Path(str(out) + ".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"Verified {len(rows)} test inputs and checkpoint hashes", flush=True)
EOF
"$PY" -m aic.predict_roi --policy-json "$POLICY_JSON" --policy "$POLICY" \
  --data "$TEST" --test-csv "$TEST/test.csv" --out "$OUT" --zip
"$PY" - "$OUT.zip" "$TEST" <<'EOF'
import hashlib, io, json, sys, zipfile
import numpy as np, pandas as pd
from PIL import Image
zpath, test = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zpath)
sub = pd.read_csv(io.BytesIO(z.read("submission.csv")))
tmpl = pd.read_csv(f"{test}/submission.csv")
assert sub.columns.tolist() == ["img_path", "prediction_path"]
assert sub.img_path.tolist() == tmpl.img_path.tolist() and sub.prediction_path.tolist() == tmpl.prediction_path.tolist()
assert len(z.namelist()) == len(set(z.namelist())) == len(sub) + 1, "duplicate or extra ZIP entries"
assert set(z.namelist()) == {"submission.csv", *sub.prediction_path}, "unexpected ZIP contents"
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
manifest_path = zpath.removesuffix(".zip") + ".manifest.json"
with open(manifest_path) as f:
    manifest = json.load(f)
with open(zpath, "rb") as f:
    digest = hashlib.sha256(f.read()).hexdigest()
manifest.update(submission_sha256=digest, format_verified=True, mask_count=len(sub))
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(f"SHA256 {digest}")
EOF
