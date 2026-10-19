#!/usr/bin/env bash
# Remote (H100) experiment runner: fine-tune "arms" of a fixed parent, soup them, evaluate, upload.
# Read remote/README.md first. Resumable: finished runs are skipped on a re-run.
#
# DATA=<root with stage1/ stage2/ nano/ test_stage2/> WORK=<scratch dir> POMF_KEY=<key> \
#   [GPUS=0,1,..] [WORKERS=8] [PY=python] bash remote/run_arms.sh remote/<exp>.env
set -euo pipefail
EXP=$(realpath "$1")
source "$EXP"  # TAG, BASE_N, REF_VAL, ARMS=("name|index csv|lr|extra train flags" ...)
CODE=$(cd "$(dirname "$0")/.." && pwd)
: "${DATA:?}" "${WORK:?}" "${POMF_KEY:?}" "${TAG:?}" "${BASE_N:?}" "${REF_VAL:?}"
export POMF_KEY
PY=${PY:-python}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
IN=$WORK/inputs
RUNS=$WORK/runs_$TAG
OUT=$WORK/out_$TAG
LOGS=$OUT/logs
mkdir -p "$IN" "$RUNS" "$LOGS"
export AIC_ROOT=$WORK  # scripts/eval_roi.py reads $AIC_ROOT/data_stage2/<img> and its val split under runs_omp/
cd "$CODE"
step() { echo "== $* $(date '+%F %T')" | tee -a "$LOGS/steps.log"; }

step "inputs"
$PY scripts/pomf.py down "remote/${TAG}_inputs.txt" -d "$IN"
(cd "$IN" && unzip -oq meta.zip)  # final_index.csv final_index_nano.csv val_split.csv
mkdir -p "$WORK/runs_omp/logs/s2_light2_lr1e4"
cp "$IN/val_split.csv" "$WORK/runs_omp/logs/s2_light2_lr1e4/val_split.csv"
ln -sfn "$(realpath "$DATA")" "$WORK/data_stage2"

step "preflight"
$PY - "$DATA" "$IN" <<'EOF' | tee "$LOGS/preflight.txt"
# every file the indexes reference must exist: aic.train silently substitutes missing files
import sys
from pathlib import Path
import pandas as pd
import torch
data, inp = Path(sys.argv[1]), Path(sys.argv[2])
print("torch", torch.__version__, "cuda", torch.version.cuda,
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
bad = 0
for name, cols in (("final_index.csv", ["orgl_img_path", "chng_img_path", "gt_path"]),
                   ("final_index_nano.csv", ["orgl_img_path", "chng_img_path", "gt_path"]),
                   ("val_split.csv", ["img_path", "mask_path"])):
    df = pd.read_csv(inp / name, low_memory=False)
    paths = pd.unique(pd.concat([df[c] for c in cols if c in df]).dropna().astype(str))
    missing = [p for p in paths if p and not (data / p).is_file()]
    bad += len(missing)
    print(f"{name}: {len(paths)} files referenced, {len(missing)} missing", missing[:3])
test = data / "test_stage2"
rows = pd.read_csv(test / "test.csv")["img_path"].astype(str)
miss = sum(not (test / p).is_file() for p in rows)
bad += miss + (not (test / "submission.csv").is_file())
print(f"test_stage2: {len(rows)} rows, {miss} missing, template {(test / 'submission.csv').is_file()}")
sys.exit(1 if bad else 0)
EOF

evalpred() {  # name A B: stage2 val thresholds -> test zip (+ latency) -> test-like val proxy
  local n=$1 a=$2 b=$3
  [ -f "$OUT/fit_$n.json" ] && return 0
  $PY scripts/eval_roi.py --a "$a" --b "$b" --out "$OUT/$n.json" > "$LOGS/eval_$n.log" 2>&1
  $PY -m aic.predict_roi --policy-json "$OUT/$n.json" --policy roi_gateA_nogate --data "$DATA/test_stage2" \
    --test-csv "$DATA/test_stage2/test.csv" --out "$OUT/roi_${TAG}_${n}_nogate" --zip > "$LOGS/predict_$n.log" 2>&1
  $PY - "$OUT/roi_${TAG}_${n}_nogate.zip" "$DATA/test_stage2" <<'EOF' >> "$LOGS/predict_$n.log"
import io, sys, zipfile
import numpy as np, pandas as pd
from PIL import Image
z = zipfile.ZipFile(sys.argv[1])
sub = pd.read_csv(io.BytesIO(z.read("submission.csv")))
tmpl = pd.read_csv(f"{sys.argv[2]}/submission.csv")
assert sub.columns.tolist() == ["img_path", "prediction_path"]
assert sub.img_path.tolist() == tmpl.img_path.tolist() and sub.prediction_path.tolist() == tmpl.prediction_path.tolist()
bad, area = 0, []
for ip, pp in zip(sub.img_path, sub.prediction_path):
    m = Image.open(io.BytesIO(z.read(pp)))
    with Image.open(f"{sys.argv[2]}/{ip}") as im:
        size = im.size
    a = np.asarray(m)
    bad += (m.mode != "L") or (m.size != size) or not set(np.unique(a)) <= {0, 255}
    area.append((a > 0).mean())
area = np.array(area)
print(f"format ok, bad masks {bad}; frames with mask >=1%: {(area >= 0.01).mean():.3f}, empty: {(area == 0).mean():.3f}")
assert bad == 0
EOF
  rm -rf "$OUT/roi_${TAG}_${n}_nogate"
  $PY scripts/eval_roi.py --fit-1024 --a "$a" --b "$b" --out "$OUT/fit_$n.json" > "$LOGS/fit_$n.log" 2>&1
}

step "eval base = reproducibility check before any training (REF_VAL $REF_VAL)"
( export CUDA_VISIBLE_DEVICES=${GPUS%%,*}; evalpred base "$IN/base_A.pth" "$IN/base_B.pth" )
$PY - "$OUT/base.json" "$REF_VAL" <<'EOF' | tee -a "$LOGS/steps.log"
import json, sys
v = json.load(open(sys.argv[1]))["roi_gateA_nogate"]["aic"]
ok = abs(v - float(sys.argv[2])) <= 0.003
print(f"base val AIC {v:.4f} vs reference {sys.argv[2]}: "
      f"{'OK' if ok else 'MISMATCH: stop and report (data or environment differ from ours)'}")
sys.exit(0 if ok else 1)
EOF

train() {  # run size init index lr extra -> $RUNS/<run>/{best,last}.pth (EMA only, the one we use)
  local run=$1 size=$2 init=$3 index=$4 lr=$5 extra=$6 crop="" keep=best.pth
  [ "$size" = 384 ] && crop=--native-crop && keep=last.pth
  [ -f "$RUNS/$run/DONE" ] && return 0
  # recipe = scripts/slurm/stage2_transfer.sbatch (old-parent arms: 4 x 25k samples)
  if $PY -m aic.train --data "$DATA" --mask-data "$DATA" --index "$IN/$index" \
      --out "$RUNS/$run" --log-dir "$RUNS/logs/$run" --run-name "$run" --no-auto-data \
      --encoder tu-maxvit_tiny_tf_512.in1k --encoder-weights none --decoder unet --decoder-channels 128 64 32 16 8 \
      --size "$size" --img-size "$size" --drop-path 0.1 --forensic-activation abs --no-decoder-attention \
      --classifier-mode encoder --mask-evidence-fraction 0.005 --epochs 4 --batch-size 12 --lr "$lr" \
      --encoder-lr-scale 1.0 --weight-decay 0.01 --warmup-ratio 0.05 --lr-schedule cosine \
      --num-workers "${WORKERS:-8}" --seed 42 --neg-fraction 0.20 --stage2-fraction 0.75 \
      --fpr-neg-kinds src_neg,stage1_neg --small-boost 0.0 --input-unshuffle 1 --augmentation-size 1024 \
      --cls-weight 0.5 --dice-weight 1.0 --bce-weight 1.0 --lovasz-weight 0.5 --aux-weight 0.25 \
      --edge-weight 0.2 --positive-only-mask-loss --negative-area-weight 0.1 --negative-area-target 0.005 \
      --boundary-radius 2 --soft-mask --ema-decay 0.999 --aug-preset mild_freq --channels-last \
      --epoch-samples 25000 --init-from "$init" --init-relaxed --eval-before-train --no-comet $crop $extra \
      > "$LOGS/$run.log" 2>&1; then
    find "$RUNS/$run" -name '*.pth' ! -name "$keep" -delete
    $PY scripts/strip_ckpt.py "$RUNS/$run/$keep" >> "$LOGS/$run.log"
    touch "$RUNS/$run/DONE"
  else
    echo "FAILED $run (see logs/$run.log)" | tee -a "$LOGS/steps.log"
  fi
}

step "train ${#ARMS[@]} arms on GPUs $GPUS"
RUNLIST=()
for spec in "${ARMS[@]}"; do
  IFS='|' read -r arm index lr extra <<< "$spec"
  RUNLIST+=("A448_$arm|448|$IN/parent_A.pth|$index|$lr|$extra" "B384_$arm|384|$IN/parent_B.pth|$index|$lr|$extra")
done
IFS=, read -ra G <<< "$GPUS"
for gi in "${!G[@]}"; do
  (
    export CUDA_VISIBLE_DEVICES=${G[$gi]}
    for ri in "${!RUNLIST[@]}"; do
      [ $((ri % ${#G[@]})) = "$gi" ] || continue
      IFS='|' read -r run size init index lr extra <<< "${RUNLIST[$ri]}"
      train "$run" "$size" "$init" "$index" "$lr" "$extra"
    done
  ) &
done
wait

step "soups"
As=() Bs=() OK=()
for spec in "${ARMS[@]}"; do
  arm=${spec%%|*}
  if [ -f "$RUNS/A448_$arm/DONE" ] && [ -f "$RUNS/B384_$arm/DONE" ]; then
    OK+=("$arm"); As+=("$RUNS/A448_$arm/best.pth"); Bs+=("$RUNS/B384_$arm/last.pth")
  fi
done
[ ${#OK[@]} -gt 0 ] || { echo "no arm finished"; exit 1; }
W1=$(printf ' 1%.0s' "${OK[@]}")
mkdir -p "$OUT/soup_new" "$OUT/soup_all"
$PY scripts/soup.py --out "$OUT/soup_new/A.pth" "${As[@]}"
$PY scripts/soup.py --out "$OUT/soup_new/B.pth" "${Bs[@]}"
# base_{A,B}.pth already average BASE_N members: weighting it BASE_N : 1 : 1 ... == uniform over all members
$PY scripts/soup.py --out "$OUT/soup_all/A.pth" --weights "$BASE_N" $W1 "$IN/base_A.pth" "${As[@]}"
$PY scripts/soup.py --out "$OUT/soup_all/B.pth" --weights "$BASE_N" $W1 "$IN/base_B.pth" "${Bs[@]}"

step "eval soups"
evalpred soup_new "$OUT/soup_new/A.pth" "$OUT/soup_new/B.pth"
evalpred soup_all "$OUT/soup_all/A.pth" "$OUT/soup_all/B.pth"

step "summary + upload"
{
  echo "# $TAG on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)"
  echo "arms done (${#OK[@]}/${#ARMS[@]}): ${OK[*]}"
  grep -h FAILED "$LOGS/steps.log" || true
  for n in base soup_new soup_all; do
    $PY -c "import json, sys; g = json.load(open('$OUT/$n.json'))['roi_gateA_nogate']; f = json.load(open('$OUT/fit_$n.json'))['roi_gateA_nogate']; print('$n: val %.4f fit %.4f dice %.4f fpr %.4f' % (g['aic'], f['aic'], g['dice'], g['fpr']))"
    grep -h -E "^latency|format ok" "$LOGS/predict_$n.log" | sed 's/^/    /'
  done
} > "$OUT/SUMMARY.md"
tar -czf "$OUT/results_$TAG.tgz" -C "$OUT" logs SUMMARY.md $(cd "$OUT" && ls *.json *.npz 2>/dev/null) \
  -C "$RUNS" $(cd "$RUNS" && ls -d */history.json */config.json 2>/dev/null)
for n in soup_new soup_all; do cp "$OUT/$n/A.pth" "$OUT/${n}_A.pth"; cp "$OUT/$n/B.pth" "$OUT/${n}_B.pth"; done
for arm in "${OK[@]}"; do
  cp "$RUNS/A448_$arm/best.pth" "$OUT/arm_${arm}_A.pth"; cp "$RUNS/B384_$arm/last.pth" "$OUT/arm_${arm}_B.pth"
done
(cd "$OUT" && $PY "$CODE/scripts/pomf.py" up results_$TAG.tgz roi_${TAG}_*_nogate.zip soup_*_[AB].pth arm_*_[AB].pth \
  > "uploads_$TAG.txt")
MANIFEST=$(cd "$OUT" && $PY "$CODE/scripts/pomf.py" up "uploads_$TAG.txt")
echo "$MANIFEST" | tee -a "$OUT/SUMMARY.md"
cat "$OUT/SUMMARY.md"
step "done"
