"""Dump the fused ROI probability map (uint8 PNG) and the B crop box of every stage2 val frame, for offline EDA and
post-processing search on CPU. Same pipeline as scripts/eval_roi.py / aic.predict_roi; --fit-1024 = test-like val
(the exact transform and seeds of eval_roi --fit-1024).
python scripts/dump_roi.py --a A.pth --b B.pth --out DIR [--fit-1024]
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mine_negatives import fit_1024  # noqa: E402
from aic.data import encoder_preprocessing  # noqa: E402
from aic.roi import GraphedSegmenter, load_segmenter, roi_predict  # noqa: E402

W = Path(os.environ.get("AIC_ROOT", "/scratch/ws/aaturevich-aic"))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--a", required=True)
p.add_argument("--b", required=True)
p.add_argument("--out", required=True)
p.add_argument("--fit-1024", action="store_true")
args = p.parse_args()
A, SA, _, sa = load_segmenter(args.a)
B, SB, _, _ = load_segmenter(args.b)
A, crops = GraphedSegmenter(A, SA), [(GraphedSegmenter(B, SB), SB)]
interp = encoder_preprocessing(sa["encoder"])["interpolation"]
val = pd.read_csv(W / "runs_omp/logs/s2_light2_lr1e4/val_split.csv")
val = val[val["stage"] == "stage2"].reset_index(drop=True)
out = Path(args.out)
(out / "maps").mkdir(parents=True, exist_ok=True)
rows = []
for i, r in enumerate(val.itertuples(index=False)):
    img = cv2.cvtColor(cv2.imread(str(W / "data_stage2" / r.img_path)), cv2.COLOR_BGR2RGB)
    oh, ow = img.shape[:2]
    if args.fit_1024:
        img = fit_1024(img, i)
    pa, roi, ca, cb, cov = roi_predict(img, A, SA, crops, interp, select="mass", fuse="replace")
    cv2.imwrite(str(out / "maps" / f"{i:05d}.png"), np.round(roi * 255).astype(np.uint8))
    ys, xs = np.nonzero(cov)
    box = (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1) if len(ys) else (-1, -1, -1, -1)
    rows.append({"i": i, "img_path": r.img_path, "mask_path": r.mask_path, "label": r.label,
                 "area_frac": r.area_frac, "source": r.source, "group": r.group, "h": img.shape[0], "w": img.shape[1],
                 "orig_h": oh, "orig_w": ow, "y0": box[0], "x0": box[1], "y1": box[2], "x1": box[3],
                 "cls_a": ca, "cls_b": max(cb) if cb else ca})
    if i % 500 == 0:
        print(i, len(val), flush=True)
pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
print("dumped", len(rows), "->", out, flush=True)
