"""Stage2 val evaluation of the ROI pipeline (aic.roi, the same code as aic.predict_roi).

AIC_ROOT=<workspace> python scripts/eval_roi.py --a A.pth --b B1.pth [--b B2.pth ...] \
    [--select mass|peak] [--fuse replace|max|mean] --out eval.json
Val split: <AIC_ROOT>/runs_omp/logs/s2_light2_lr1e4/val_split.csv (stage2 rows only).
Policies (mask and cls thresholds swept on this val, like train-time tuning):
  A_only      A full frame, gated by A's cls head
  roi_gateA   A outside the crops, B inside, frame gated by A's cls
  roi_gateB   same, gated by max cls over B crops
  roi_gateAB  same, kept if max(cls_A, cls_B) >= t
  *_safe      the frame gate may drop at most 2% of val positives (robustness option)
The JSON keeps the pipeline config; aic.predict_roi reads it. Raw per-image arrays go to <out>.npz.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

W = Path(os.environ.get("AIC_ROOT", "/scratch/ws/aaturevich-aic"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import encoder_preprocessing  # noqa: E402
from aic.roi import GraphedSegmenter, load_segmenter, roi_predict  # noqa: E402

MASK_T = np.round(np.arange(0.30, 0.86, 0.05), 2)
CLS_T = np.round(np.concatenate([[0.0], np.arange(0.05, 0.96, 0.05)]), 2)
BUCKETS = [("lt_1pct", 0, .01), ("1_3pct", .01, .03), ("3_8pct", .03, .08), ("ge_8pct", .08, 1.1)]

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--a", required=True)
p.add_argument("--b", action="append", required=True, help="B checkpoint per crop, larger crops first")
p.add_argument("--select", default="mass", choices=["mass", "peak"])
p.add_argument("--fuse", default="replace", choices=["replace", "max", "mean"])
p.add_argument("--out", required=True)
p.add_argument("--oracle", action="store_true",
               help="diagnostic upper bound: first crop centred on the GT bbox of positives")
args = p.parse_args()

A, SA, FA, sa = load_segmenter(args.a)
A = GraphedSegmenter(A, SA)
loaded = {}
for path in args.b:
    if path not in loaded:
        model, size, flops, _ = load_segmenter(path)
        loaded[path] = (GraphedSegmenter(model, size), size, flops)
crops = [(loaded[b][0], loaded[b][1]) for b in args.b]
total = FA + sum(loaded[b][2] for b in args.b)
INTERP = encoder_preprocessing(sa["encoder"])["interpolation"]
print(f"A {SA}px + B {[c[1] for c in crops]} = {total:.3f} strict GFLOPs, select={args.select} fuse={args.fuse}",
      flush=True)

val = pd.read_csv(W / "runs_omp/logs/s2_light2_lr1e4/val_split.csv")
val = val[val["stage"] == "stage2"].reset_index(drop=True)
root = W / "data_stage2"
rec = {"A": [], "roi": [], "ca": [], "cb": [], "pos": [], "area": [], "source": []}
for i, r in enumerate(val.itertuples(index=False)):
    img = cv2.cvtColor(cv2.imread(str(root / r.img_path)), cv2.COLOR_BGR2RGB)
    gt, center = None, None
    if r.label == 1:
        gt = cv2.imread(str(root / r.mask_path), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 128
        ys, xs = np.nonzero(gt)
        if args.oracle and len(ys):
            center = ((ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2)
    pa, proi, ca, cb = roi_predict(img, A, SA, crops, INTERP, select=args.select, fuse=args.fuse,
                                   oracle_center=center)
    if gt is not None:
        g = gt.sum()
        for key, prob in (("A", pa), ("roi", proi)):
            rec[key].append([2 * ((prob >= t) & gt).sum() / ((prob >= t).sum() + g + 1e-6) for t in MASK_T])
    else:
        for key, prob in (("A", pa), ("roi", proi)):
            rec[key].append([(prob >= t).mean() >= 0.01 for t in MASK_T])
    rec["ca"].append(ca)
    rec["cb"].append(max(cb) if cb else ca)
    rec["pos"].append(r.label == 1)
    rec["area"].append(float(r.area_frac) if r.label == 1 else 0.0)
    rec["source"].append(str(r.source))
    if i % 500 == 0:
        print(i, len(val), flush=True)

out = Path(args.out)
pos, area = np.array(rec["pos"]), np.array(rec["area"])
np.savez_compressed(out.with_suffix(".npz"), **{k: np.array(v) for k, v in rec.items()}, mask_t=MASK_T)
summary = {"config": {"a": args.a, "b": args.b, "sizes": [SA] + [c[1] for c in crops], "select": args.select,
                      "fuse": args.fuse, "oracle": args.oracle},
           "gflops": {"A": round(FA, 4), "total": round(total, 4)}}
gates = (("A_only", "A", np.array(rec["ca"])), ("roi_gateA", "roi", np.array(rec["ca"])),
         ("roi_gateB", "roi", np.array(rec["cb"])), ("roi_gateAB", "roi", np.maximum(rec["ca"], rec["cb"])))
for suffix, min_pass in (("", 0.0), ("_safe", 0.98)):
    for name, key, gate in gates:
        m = np.array(rec[key], dtype=float)  # dice for positives, false-alarm flag for negatives
        best = None
        for ct in CLS_T:
            keep = gate >= ct
            if keep[pos].mean() < min_pass:
                continue
            D = np.where(keep[pos, None], m[pos], 0.0).mean(0)
            Fp = np.where(keep[~pos, None], m[~pos], 0.0).mean(0)
            aic = 2 * D * (1 - Fp) / (D + (1 - Fp))
            k = int(aic.argmax())
            if best is None or aic[k] > best["aic"]:
                best = {"aic": round(float(aic[k]), 4), "dice": round(float(D[k]), 4),
                        "fpr": round(float(Fp[k]), 4), "mask_t": float(MASK_T[k]), "cls_t": float(ct),
                        "pos_pass": round(float(keep[pos].mean()), 4), "_k": k, "_keep": keep}
        k, keep = best.pop("_k"), best.pop("_keep")
        dpos = np.where(keep[pos], m[pos][:, k], 0.0)
        for b, lo, hi in BUCKETS:
            sel = (area[pos] >= lo) & (area[pos] < hi)
            best[f"dice_{b}"] = round(float(dpos[sel].mean()), 4)
            best[f"miss_{b}"] = round(float((dpos[sel] < 0.1).mean()), 4)
        summary[name + suffix] = best
        print(name + suffix, json.dumps(best), flush=True)
out.write_text(json.dumps(summary, indent=2))
