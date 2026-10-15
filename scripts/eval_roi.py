"""Stage2 val evaluation of the two-pass ROI pipeline (aic.roi, same code as aic.predict_roi).

AIC_ROOT=<workspace> python scripts/eval_roi.py <A.pth> <B.pth> [out.json]   (val split: runs_omp/logs/s2_light2_lr1e4/val_split.csv)
Policies (thresholds swept on this val, like train-time tuning):
  A_only      A full frame, gated by A's cls head
  roi_gateA   A outside the crop, B inside, frame gated by A's cls
  roi_gateB   same, gated by B's cls (crop-level)
  roi_gateAB  same, kept if max(cls_A, cls_B) >= t
"""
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
from aic.roi import load_segmenter, roi_predict  # noqa: E402

MASK_T = np.round(np.arange(0.30, 0.86, 0.05), 2)
CLS_T = np.round(np.concatenate([[0.0], np.arange(0.05, 0.96, 0.05)]), 2)
BUCKETS = [("lt_1pct", 0, .01), ("1_3pct", .01, .03), ("3_8pct", .03, .08), ("ge_8pct", .08, 1.1)]

A, SA, FA, sa = load_segmenter(sys.argv[1])
B, SB, FB, _ = load_segmenter(sys.argv[2])
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else W / "work_omp" / "eval_roi.json"
INTERP = encoder_preprocessing(sa["encoder"])["interpolation"]
print(f"A {SA}px {FA:.3f} GFLOPs + B {SB}px {FB:.3f} GFLOPs = {FA + FB:.3f}", flush=True)

val = pd.read_csv(W / "runs_omp/logs/s2_light2_lr1e4/val_split.csv")
val = val[val["stage"] == "stage2"].reset_index(drop=True)
root = W / "data_stage2"
rec = {"A": [], "roi": [], "ca": [], "cb": [], "pos": [], "area": [], "source": []}
for i, r in enumerate(val.itertuples(index=False)):
    img = cv2.cvtColor(cv2.imread(str(root / r.img_path)), cv2.COLOR_BGR2RGB)
    pa, proi, ca, cb = roi_predict(img, A, SA, B, SB, INTERP)
    if r.label == 1:
        gt = cv2.imread(str(root / r.mask_path), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 128
        g = gt.sum()
        for key, p in (("A", pa), ("roi", proi)):
            rec[key].append([2 * ((p >= t) & gt).sum() / ((p >= t).sum() + g + 1e-6) for t in MASK_T])
    else:
        for key, p in (("A", pa), ("roi", proi)):
            rec[key].append([(p >= t).mean() >= 0.01 for t in MASK_T])
    rec["ca"].append(ca)
    rec["cb"].append(cb)
    rec["pos"].append(r.label == 1)
    rec["area"].append(float(r.area_frac) if r.label == 1 else 0.0)
    rec["source"].append(str(r.source))
    if i % 500 == 0:
        print(i, len(val), flush=True)

pos, area = np.array(rec["pos"]), np.array(rec["area"])
np.savez_compressed(OUT.with_suffix(".npz"), **{k: np.array(v) for k, v in rec.items()},
                    mask_t=MASK_T)
summary = {"gflops": {"A": round(FA, 4), "B": round(FB, 4), "total": round(FA + FB, 4)}}
gates = (("A_only", "A", np.array(rec["ca"])), ("roi_gateA", "roi", np.array(rec["ca"])),
         ("roi_gateB", "roi", np.array(rec["cb"])), ("roi_gateAB", "roi", np.maximum(rec["ca"], rec["cb"])))
# "_safe": robustness option, the frame gate may drop at most 2% of val positives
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
OUT.write_text(json.dumps(summary, indent=2))
