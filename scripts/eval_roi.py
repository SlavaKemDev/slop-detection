"""Stage2 val evaluation of the ROI pipeline (aic.roi, the same code as aic.predict_roi).

AIC_ROOT=<workspace> python scripts/eval_roi.py --a A.pth --b B1.pth [--b B2.pth ...] \
    [--select mass|mass2|peak] [--fuse replace|max|mean] [--oracle] --out eval.json
Val split: <AIC_ROOT>/runs_omp/logs/s2_light2_lr1e4/val_split.csv (stage2 rows only).
Policies (all thresholds swept on this val, like train-time tuning):
  A_only      A full frame, gated by A's cls head
  roi_gateX   pixels inside B crops thresholded at mask_t, the rest of A's map at mask_t_out
              (1.01 = A ignored outside the crops); frame kept if gate X >= cls_t, X in A / B / AB
  *_safe      the frame gate may drop at most 2% of val positives (robustness option)
  *_nogate    no frame gate (cls_t = 0)
The JSON keeps the pipeline config; aic.predict_roi reads it. Per-image counts go to <out>.npz.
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
from aic.data import encoder_preprocessing, recompress  # noqa: E402
from aic.roi import GraphedSegmenter, _window_score, load_segmenter, roi_predict  # noqa: E402

T_IN = np.round(np.arange(0.30, 0.86, 0.05), 2)
T_OUT = np.append(T_IN, 1.01)
CLS_T = np.round(np.concatenate([[0.0], np.arange(0.05, 0.96, 0.05)]), 2)
BUCKETS = [("lt_1pct", 0, .01), ("1_3pct", .01, .03), ("3_8pct", .03, .08), ("ge_8pct", .08, 1.1)]
TOPK = (0.0025, 0.005, 0.0099)  # fallback mask sizes as fractions of the frame, all below the 1% false-alarm area


def fit_1024(img, seed):
    """Test-like frame (every stage2 test frame has its longer side at 1024): resample to longer side 1024
    with a deterministic +-12 px jitter of the shorter side and re-save q100, as `--fit-1024` in training."""
    h, w = img.shape[:2]
    s, j = 1024 / max(h, w), int(np.random.default_rng(seed).integers(-12, 13))
    nw, nh = (1024, min(1024, round(h * s) + j)) if w >= h else (min(1024, round(w * s) + j), 1024)
    return recompress(cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC), 100)


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--a", required=True)
p.add_argument("--b", action="append", required=True, help="B checkpoint per crop, larger crops first")
p.add_argument("--select", default="mass", choices=["mass", "mass2", "peak"])
p.add_argument("--fuse", default="replace", choices=["replace", "max", "mean"])
p.add_argument("--out", required=True)
p.add_argument("--oracle", action="store_true",
               help="diagnostic upper bound: first crop centred on the GT bbox of positives")
p.add_argument("--val-csv", default=None,
               help="other eval rows (img_path, mask_path, label, stage, area_frac, source), e.g. generated "
                    "genval edits; default: the team stage2 val split")
p.add_argument("--fit-1024", action="store_true",
               help="test-like proxy: every frame resampled to longer side 1024 (+-12 px) and re-saved q100")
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
print(f"A {SA}px + B {[c[1] for c in crops]} = {total:.3f} strict GFLOPs, select={args.select} fuse={args.fuse}"
      f" oracle={args.oracle}", flush=True)

val = pd.read_csv(args.val_csv or W / "runs_omp/logs/s2_light2_lr1e4/val_split.csv")
val = val[val["stage"] == "stage2"].reset_index(drop=True)
root = W / "data_stage2"
keys = ("tp_a", "p_a", "tp_in", "p_in", "tp_out", "p_out", "g", "hw", "ca", "cb", "pos", "area", "source", "peak", "tp_k",
        "cover", "a_in", "win_ratio")
rec = {k: [] for k in keys}
for i, r in enumerate(val.itertuples(index=False)):
    img = cv2.cvtColor(cv2.imread(str(root / r.img_path)), cv2.COLOR_BGR2RGB)
    if args.fit_1024:
        img = fit_1024(img, i)  # the GT below is resized to the new frame size
    gt, center = np.zeros(img.shape[:2], bool), None
    if r.label == 1:
        gt = cv2.imread(str(root / r.mask_path), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 128
        ys, xs = np.nonzero(gt)
        if args.oracle and len(ys):
            center = ((ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2)
    pa, roi, ca, cb, cov = roi_predict(img, A, SA, crops, INTERP, select=args.select, fuse=args.fuse,
                                       oracle_center=center)
    rin, rout, gin, gout = roi[cov], roi[~cov], gt[cov], gt[~cov]
    rec["tp_a"].append([((pa >= t) & gt).sum() for t in T_IN])
    rec["p_a"].append([(pa >= t).sum() for t in T_IN])
    rec["tp_in"].append([((rin >= t) & gin).sum() for t in T_IN])
    rec["p_in"].append([(rin >= t).sum() for t in T_IN])
    rec["tp_out"].append([((rout >= t) & gout).sum() for t in T_OUT])
    rec["p_out"].append([(rout >= t).sum() for t in T_OUT])
    rec["g"].append(gt.sum())
    rec["hw"].append(gt.size)
    rec["ca"].append(ca)
    rec["cb"].append(max(cb) if cb else ca)
    rec["pos"].append(r.label == 1)
    rec["area"].append(float(r.area_frac) if r.label == 1 else 0.0)
    rec["source"].append(str(r.source))
    # metric-aware fallback diagnostics: a mask of the top-k fused-probability pixels with k < 1% of the frame is never
    # a false alarm on a clean frame (FPR counts area >= 1% only) but scores Dice on a positive it overlaps
    flat = roi.ravel()
    rec["peak"].append(float(flat.max()))
    rec["tp_k"].append([int(gt.ravel()[np.argpartition(flat, -max(1, int(f * flat.size)))[-max(1, int(f * flat.size)):]].sum())
                        for f in TOPK])
    # crop-placement diagnostics (oracle gap): GT share inside the B crop, A's max probability inside the GT, and the
    # window score of the GT-centred window relative to the chosen (best) window
    rec["cover"].append(float(gt[cov].sum() / max(1, gt.sum())))
    rec["a_in"].append(float(pa[gt].max()) if gt.any() else 0.0)
    small = cv2.resize(pa, (pa.shape[1] // 8, pa.shape[0] // 8), interpolation=cv2.INTER_AREA)
    score = _window_score(small, crops[0][1] // 8, args.select)
    ys, xs = np.nonzero(gt)
    gy = min(score.shape[0] - 1, (ys.min() + ys.max()) // 16) if len(ys) else 0
    gx = min(score.shape[1] - 1, (xs.min() + xs.max()) // 16) if len(xs) else 0
    rec["win_ratio"].append(float(score[gy, gx] / max(score.max(), 1e-9)) if len(ys) else 0.0)
    if i % 500 == 0:
        print(i, len(val), flush=True)

out = Path(args.out)
R = {k: np.array(v) for k, v in rec.items()}
np.savez_compressed(out.with_suffix(".npz"), **R, t_in=T_IN, t_out=T_OUT, topk=np.array(TOPK))
pos, area, g, hw = R["pos"], R["area"], R["g"][:, None, None], R["hw"][:, None, None]
# per image x t_in x t_out: Dice (positives) and false alarm (negatives) of the combined mask
tp = R["tp_in"][:, :, None] + R["tp_out"][:, None, :]
pr = R["p_in"][:, :, None] + R["p_out"][:, None, :]
dice_roi, fa_roi = 2 * tp / (pr + g + 1e-6), (pr / hw) >= 0.01
dice_a = (2 * R["tp_a"] / (R["p_a"] + R["g"][:, None] + 1e-6))[:, :, None]
fa_a = ((R["p_a"] / R["hw"][:, None]) >= 0.01)[:, :, None]
summary = {"config": {"a": args.a, "b": args.b, "sizes": [SA] + [c[1] for c in crops], "select": args.select,
                      "fuse": args.fuse, "oracle": args.oracle},
           "gflops": {"A": round(FA, 4), "total": round(total, 4)}}
gates = (("A_only", dice_a, fa_a, R["ca"]), ("roi_gateA", dice_roi, fa_roi, R["ca"]),
         ("roi_gateB", dice_roi, fa_roi, R["cb"]), ("roi_gateAB", dice_roi, fa_roi, np.maximum(R["ca"], R["cb"])))
# "_nogate": no frame-level cls gate at all (cls_t = 0); on the server the gate was neutral (+0.003 without)
for suffix, min_pass, cls_grid in (("", 0.0, CLS_T), ("_safe", 0.98, CLS_T), ("_nogate", 0.0, [0.0])):
    for name, dice, fa, gate in gates:
        best = None
        for ct in cls_grid:
            keep = gate >= ct
            if keep[pos].mean() < min_pass:
                continue
            D = np.where(keep[pos, None, None], dice[pos], 0.0).mean(0)
            Fp = np.where(keep[~pos, None, None], fa[~pos], 0.0).mean(0)
            aic = 2 * D * (1 - Fp) / (D + (1 - Fp))
            ti, to = np.unravel_index(int(aic.argmax()), aic.shape)
            if best is None or aic[ti, to] > best["aic"]:
                best = {"aic": round(float(aic[ti, to]), 4), "dice": round(float(D[ti, to]), 4),
                        "fpr": round(float(Fp[ti, to]), 4), "mask_t": float(T_IN[ti]),
                        "mask_t_out": float(T_OUT[to]) if name != "A_only" else float(T_IN[ti]),
                        "cls_t": float(ct), "pos_pass": round(float(keep[pos].mean()), 4),
                        "_ix": (ti, to), "_keep": keep}
        (ti, to), keep = best.pop("_ix"), best.pop("_keep")
        dpos = np.where(keep[pos], dice[pos][:, ti, to], 0.0)
        for b, lo, hi in BUCKETS:
            sel = (area[pos] >= lo) & (area[pos] < hi)
            best[f"dice_{b}"] = round(float(dpos[sel].mean()), 4)
            best[f"miss_{b}"] = round(float((dpos[sel] < 0.1).mean()), 4)
        summary[name + suffix] = best
        print(name + suffix, json.dumps(best), flush=True)
out.write_text(json.dumps(summary, indent=2))
