#!/usr/bin/env bash
# One warm stage2-focus run with deployment-aligned small-mask epoch selection; no downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
data_dir=${FINAL_DATA_DIR:-/workspace/final-data}
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
submission_root=${FINAL_SUBMISSION_DIR:-/workspace/submissions}
parent="$run_dir/maxvit-576-fusion-posdice/best.pth"
name=maxvit-576-fusion-posdice-warm-stage2-99-smallmask
[[ -f "$parent" && -f "$data_dir/index.csv" ]] || { echo 'Completed parent and fixed manifest required.' >&2; exit 1; }
[[ ! -e "$run_dir/$name" ]] || { echo 'Preserve existing stage2-focus output.' >&2; exit 1; }
for suffix in '' .zip .validation.json .zip.comet.json .predict.log .comet.log; do
  [[ ! -e "$submission_root/$name$suffix" ]] || { echo 'Preserve existing stage2-focus submission output.' >&2; exit 1; }
done
parent_sha=$(python - "$parent" "$data_dir/index.csv" <<'PY'
import hashlib, json, sys
from pathlib import Path
import torch
from scripts.evaluate_final_thresholds import validate_parent
p, index = map(Path, sys.argv[1:])
fixed = '2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329'
checkpoint = torch.load(p, map_location='cpu', mmap=True, weights_only=False)
validate_parent(checkpoint, history=json.loads(p.with_name('history.json').read_text()))
a = checkpoint['args']
expected = dict(encoder='tu-maxvit_tiny_tf_512.in1k', decoder='unet', size=576, epochs=16,
                no_forensic_stem=False, encoder_normalization=True, forensic_fusion=True,
                positive_only_dice=True, num_experts=1)
if (any(a.get(k) != v for k, v in expected.items()) or not checkpoint.get('ema')
        or tuple(a.get('decoder_channels', ())) != (64, 32, 16, 8, 8)
        or a.get('roi_policy') is not None or a.get('v5_core_loss', False) or a.get('keep_small_masks', False)
        or checkpoint.get('posthoc')
        or checkpoint['manifest_sha256'] != fixed or hashlib.sha256(index.read_bytes()).hexdigest() != fixed):
    raise ValueError('Require the completed16 native MaxViT576 fusion/slim positive-Dice EMA on the fixed manifest')
digest = hashlib.sha256()
with p.open('rb') as stream:
    for chunk in iter(lambda: stream.read(1024*1024), b''):
        digest.update(chunk)
if digest.hexdigest() != 'eec0137d859d7ffc301a9fc9c2d079e7811b882df07c4ec59a2ecbaec72db9e3':
    raise ValueError('Require the same frozen base16 best checkpoint as the matched warm control')
print(digest.hexdigest())
PY
)
export HF_HUB_OFFLINE=1
bash scripts/run_comet.sh -m aic.train --data "$data_dir" --index "$data_dir/index.csv" \
  --prepared-index --native-val --keep-small-masks --encoder tu-maxvit_tiny_tf_512.in1k --encoder-weights none \
  --encoder-normalization --forensic-fusion \
  --decoder unet --decoder-channels 64 32 16 8 8 --size 576 --epochs 6 \
  --batch-size 8 --epoch-samples 16000 --num-workers 6 --channels-last --seed 42 \
  --lr 0.00003 --encoder-lr-scale 1 --ema-decay 0.99 \
  --neg-fraction 0.3 --stage2-fraction 0.99 --aug-preset base --stage2-aug-preset lightfreq \
  --num-experts 1 --init-from "$parent" --init-from-ema --positive-only-dice --out "$run_dir/$name" \
  --comet-project aiijc26-slava-stage2-eda-moe --comet-name "$name"
python - "$parent" "$parent_sha" "$run_dir/$name" <<'PY'
import hashlib, json, math, sys
from pathlib import Path
import torch
parent, expected, output = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
digest = hashlib.sha256()
with parent.open('rb') as stream:
    for chunk in iter(lambda: stream.read(1024*1024), b''):
        digest.update(chunk)
initial = json.loads((output/'initial.json').read_text())
history = json.loads((output/'history.json').read_text())
config = json.loads((output/'config.json').read_text())
best = torch.load(output/'best.pth', map_location='cpu', mmap=True, weights_only=False)
last = torch.load(output/'last.pth', map_location='cpu', mmap=True, weights_only=False)
selected = max(history, key=lambda row: row['aic'])
if (digest.hexdigest() != expected or initial.get('parent_checkpoint_sha256') != expected
        or initial.get('source_state') != 'ema' or [r['epoch'] for r in history] != list(range(1, 7))
        or not all(math.isfinite(r['aic']) and 0 <= r['aic'] <= 1 for r in history)
        or config.get('keep_small_masks') is not True or best['args'].get('keep_small_masks') is not True
        or last['args'].get('keep_small_masks') is not True or last['epoch'] != 6
        or best['epoch'] != selected['epoch'] or best['best']['aic'] != selected['aic']
        or best['best']['min_area'] != 0.
        or [r['epoch'] for r in last['history']] != list(range(1, 7))):
    raise ValueError('Completed stage2-focus child or frozen parent provenance differs')
PY
bash scripts/prepare_final_submission.sh "$run_dir/$name" "$name"
