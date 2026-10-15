#!/usr/bin/env bash
# A448 and native-crop B384 warm from the same completed final MaxViT576 EMA.
set -euo pipefail
cd "$(dirname "$0")/.."
data_dir=${FINAL_DATA_DIR:-/workspace/final-data}
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
submissions=${FINAL_SUBMISSION_DIR:-/workspace/submissions}
coarse=maxvit-448-roi-coarse
fine=maxvit-384-roi-native-fine
coarse_path="$run_dir/$coarse/best.pth"
parent="$run_dir/maxvit-576-fusion-posdice/best.pth"
[[ -f "$data_dir/index.csv" && -f "$parent" ]] || { echo 'Frozen final manifest and completed MaxViT576 parent required.' >&2; exit 1; }
for name in "$coarse" "$fine"; do
  [[ ! -e "$run_dir/$name" ]] || { echo 'Preserve both trained-ROI runs.' >&2; exit 1; }
  for suffix in '' .zip .validation.json .zip.comet.json .predict.log .comet.log; do
    [[ ! -e "$submissions/$name$suffix" ]] || { echo 'Preserve existing trained-ROI submission artifacts.' >&2; exit 1; }
  done
done
parent_sha=$(python - "$data_dir/index.csv" "$parent" <<'PY'
import hashlib, json, sys
from pathlib import Path
import torch
from scripts.evaluate_final_thresholds import validate_parent
if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != '2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329':
    raise ValueError('Require the unchanged frozen final manifest')
p=Path(sys.argv[2]); checkpoint=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
validate_parent(checkpoint,history=json.loads(p.with_name('history.json').read_text()))
a=checkpoint['args']
expected=dict(encoder='tu-maxvit_tiny_tf_512.in1k',decoder='unet',size=576,epochs=16,
    num_experts=1,no_forensic_stem=False,encoder_normalization=True,forensic_fusion=True,
    encoder_weights='imagenet',positive_only_dice=True)
if (any(a.get(k)!=v for k,v in expected.items()) or not checkpoint.get('ema')
        or tuple(a.get('decoder_channels',()))!=(64,32,16,8,8) or a.get('init_from')
        or a.get('init_from_ema',False) or a.get('v5_core_loss',False)
        or checkpoint['manifest_sha256']!='2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329'):
    raise ValueError('Require the original completed16 MaxViT576 positive-Dice EMA')
digest=hashlib.sha256()
with p.open('rb') as stream:
    for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
print(digest.hexdigest())
PY
)
export HF_HUB_OFFLINE=1
coarse_sha=''
for name in "$coarse" "$fine"; do
  python - "$parent" "$parent_sha" <<'PY'
import hashlib,sys
from pathlib import Path
digest=hashlib.sha256()
with Path(sys.argv[1]).open('rb') as stream:
    for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
if digest.hexdigest()!=sys.argv[2]:
    raise ValueError('Frozen MaxViT576 parent changed before ROI training')
PY
  size=448
  extra=(--positive-only-dice)
  if [[ "$name" == "$fine" ]]; then
    size=384
    extra+=(--native-crop --roi-coarse-checkpoint "$coarse_path")
    python - "$coarse_path" "$coarse_sha" <<'PY'
import hashlib, sys
from pathlib import Path
digest = hashlib.sha256()
with Path(sys.argv[1]).open('rb') as stream:
    for chunk in iter(lambda: stream.read(1024*1024), b''):
        digest.update(chunk)
if digest.hexdigest() != sys.argv[2]:
    raise ValueError('Coarse parent changed before fine training')
PY
  fi
  bash scripts/run_comet.sh -m aic.train --data "$data_dir" --index "$data_dir/index.csv" \
    --prepared-index --native-val --encoder tu-maxvit_tiny_tf_512.in1k --encoder-weights none \
    --encoder-normalization --forensic-fusion --decoder unet --decoder-channels 64 32 16 8 8 \
    --size "$size" --epochs 6 --epoch-samples 16000 --batch-size 8 --num-workers 6 --seed 42 --channels-last \
    --lr 0.00003 --encoder-lr-scale 1 --ema-decay 0.99 --neg-fraction 0.3 --stage2-fraction 0.75 \
    --aug-preset base --stage2-aug-preset lightfreq --num-experts 1 "${extra[@]}" \
    --roi-warm-start --init-from "$parent" --init-from-ema \
    --out "$run_dir/$name" --comet-project aiijc26-slava-stage2-eda-moe --comet-name "$name"
  selected_sha=$(python - "$run_dir/$name" "$size" "$coarse_sha" "$coarse_path" "$parent" "$parent_sha" <<'PY'
import hashlib, json, math, sys
from pathlib import Path
import torch
from aic.roi import validate_roi_bundle, _validate_training_recipe
from scripts.evaluate_final_thresholds import validate_parent
run, size, expected_coarse, coarse_path = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
checkpoint = torch.load(run/'best.pth', map_location='cpu', mmap=True, weights_only=False)
history = json.loads((run/'history.json').read_text())
if size == 448:
    validate_parent(checkpoint, history=history)
elif ([row['epoch'] for row in history] != list(range(1, 7))
        or not all(type(row['aic']) in (int, float) and math.isfinite(row['aic']) and 0 <= row['aic'] <= 1 for row in history)
        or max(history, key=lambda row: row['aic'])['epoch'] != checkpoint['epoch']
        or checkpoint['best']['aic'] != history[checkpoint['epoch'] - 1]['aic']):
    raise ValueError('Fine checkpoint must be the completed six-epoch run actual best')
a = checkpoint['args']
expected = dict(encoder='tu-maxvit_tiny_tf_512.in1k', decoder='unet', size=size, epochs=6, num_experts=1,
    no_forensic_stem=False, encoder_normalization=True, forensic_fusion=True,
    positive_only_dice=True, native_crop=size==384,roi_warm_start=True,encoder_weights='none')
if (any(a.get(k, False) != v for k,v in expected.items()) or not checkpoint.get('ema') or a.get('v5_core_loss', False)
        or tuple(a.get('decoder_channels', ())) != (64,32,16,8,8) or checkpoint.get('posthoc')
        or checkpoint['manifest_sha256'] != '2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329'):
    raise ValueError('Require the complete fixed trained-ROI architecture/manifest and best EMA')
_validate_training_recipe(a,checkpoint.get('initialization'))
def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
if (checkpoint['initialization']['parent_checkpoint_sha256']!=sys.argv[6]
        or sha(Path(sys.argv[5]))!=sys.argv[6]):
    raise ValueError('ROI run must retain the same frozen MaxViT576 initializer')
bundle = validate_roi_bundle(checkpoint)
if size==384:
    if not bundle or bundle['source_checkpoint_sha256'] != expected_coarse or sha(coarse_path) != expected_coarse:
        raise ValueError('Fine checkpoint must embed the same frozen coarse best checkpoint')
elif bundle is not None:
    raise ValueError('Coarse checkpoint must be a standalone full-frame model')
print(sha(run/'best.pth'))
PY
)
  [[ "$name" != "$coarse" ]] || coarse_sha=$selected_sha
  bash scripts/prepare_final_submission.sh "$run_dir/$name" "$name"
done
