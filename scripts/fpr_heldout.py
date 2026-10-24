"""False-alarm rate (area >= 1%) of ROI pairs on held-out clean photos from a domain absent from val:
nanobanana originals under <dir> that were NOT fetched for training (not in data_stage2/nano/src), test-like form
(scripts/mine_negatives.py fit_1024), thresholds from each pair's eval_roi JSON, with and without nothing else.
python scripts/fpr_heldout.py --dir /path/heldout/nano/src name:A.pth:B.pth:policy.json ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mine_negatives import W, fit_1024  # noqa: E402
from aic.data import encoder_preprocessing  # noqa: E402
from aic.roi import GraphedSegmenter, load_segmenter, mask_from, roi_predict  # noqa: E402

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--dir", required=True)
p.add_argument("pairs", nargs="+")
args = p.parse_args()
used = {f.name for f in (W / "data_stage2/nano/src").glob("*.jpg")}
files = sorted(f for f in Path(args.dir).glob("*.jpg") if f.name not in used)
print(f"{len(files)} held-out clean photos", flush=True)
imgs = [fit_1024(np.asarray(Image.open(f).convert("RGB")), i) for i, f in enumerate(files)]
for spec in args.pairs:
    name, a, b, pj = spec.split(":")
    pol = json.load(open(pj))["roi_gateA_nogate"]
    A, SA, _, sa = load_segmenter(a)
    B, SB, _, _ = load_segmenter(b)
    A, crops = GraphedSegmenter(A, SA), [(GraphedSegmenter(B, SB), SB)]
    interp = encoder_preprocessing(sa["encoder"])["interpolation"]
    area = []
    for img in imgs:
        _, roi, _, _, cov = roi_predict(img, A, SA, crops, interp, select="mass", fuse="replace")
        area.append(mask_from(roi, cov, pol["mask_t"], pol["mask_t_out"]).mean())
    area = np.array(area)
    fa = area >= 0.01
    se = np.sqrt(fa.mean() * (1 - fa.mean()) / len(fa))
    print(f"FPR_HELDOUT {name}: {fa.mean():.4f} +- {se:.4f} (t {pol['mask_t']}/{pol['mask_t_out']}), "
          f"median area of false alarms {np.median(area[fa]) if fa.any() else 0:.4f}", flush=True)
    del A, B, crops
