"""EDA of ROI errors and a post-processing search on dumped maps (scripts/dump_roi.py), CPU only.

For each frame: fused ROI probability (uint8), B crop box, GT. Every post-processing variant is scored at fixed
threshold pairs (no per-variant tuning) on stage2 val and on the test-like val; a variant is only interesting if it wins
on both and at every threshold pair. All variants end with the metric-aware fill (empty mask -> top 0.99% pixels)
unless named "nofill".
python scripts/roi_eda.py --val DIR/val --fit DIR/fit --policy 0.60 0.75 [--workers 16]
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

W = Path(os.environ.get("AIC_ROOT", "/scratch/ws/aaturevich-aic"))
FILL = 0.0099
K3 = np.ones((3, 3), np.uint8)


def thr(m, cov, ti, to):
    return np.where(cov, m >= round(ti * 255), m >= round(to * 255))


def hyst(m, cov, ti, to, d):
    hi = thr(m, cov, ti, to)
    if not hi.any():
        return hi
    lo = thr(m, cov, ti - d, to - d)
    _, lab = cv2.connectedComponents(lo.astype(np.uint8), connectivity=8)
    keep = np.unique(lab[hi])
    return np.isin(lab, keep[keep > 0])


def comps(b, mode, frac=0.0005):
    n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
    if n <= 2:
        return b
    areas = st[1:, cv2.CC_STAT_AREA]
    big = int(areas.argmax())
    if mode == "largest":
        return lab == big + 1
    keep = [i + 1 for i, a in enumerate(areas) if a >= frac * b.size or i == big]
    return np.isin(lab, keep)


def fill(b, m, cov, kind):
    if b.any() or kind == "nofill":
        return b
    n = max(1, int(FILL * m.size))
    flat = m.ravel().astype(np.int32)
    if kind == "crop" and cov.any():  # top-k inside the B crop only
        flat = np.where(cov.ravel(), flat, -1)
    out = np.zeros(m.size, bool)
    out[np.argpartition(flat, -n)[-n:]] = True
    out = out.reshape(m.shape)
    return comps(out, "largest") if kind == "blob" else out


VARIANTS = {  # name -> (mask fn(m, cov, ti, to), fill kind)
    "base+fill": (lambda m, c, a, b: thr(m, c, a, b), "global"),
    "base nofill": (lambda m, c, a, b: thr(m, c, a, b), "nofill"),
    "base+fill_crop": (lambda m, c, a, b: thr(m, c, a, b), "crop"),
    "base+fill_blob": (lambda m, c, a, b: thr(m, c, a, b), "blob"),
    "hyst0.10": (lambda m, c, a, b: hyst(m, c, a, b, 0.10), "global"),
    "hyst0.20": (lambda m, c, a, b: hyst(m, c, a, b, 0.20), "global"),
    "fill_holes": (lambda m, c, a, b: ndimage.binary_fill_holes(thr(m, c, a, b)), "global"),
    "dilate1": (lambda m, c, a, b: cv2.dilate(thr(m, c, a, b).astype(np.uint8), K3) > 0, "global"),
    "erode1": (lambda m, c, a, b: cv2.erode(thr(m, c, a, b).astype(np.uint8), K3) > 0, "global"),
    "drop_small": (lambda m, c, a, b: comps(thr(m, c, a, b), "small"), "global"),
    "largest_cc": (lambda m, c, a, b: comps(thr(m, c, a, b), "largest"), "global"),
    "crop_only": (lambda m, c, a, b: thr(m, c, a, 1.01), "global"),
}


def work(task):
    d, r, tsets = task
    m = cv2.imread(str(Path(d) / "maps" / f"{r['i']:05d}.png"), cv2.IMREAD_GRAYSCALE)
    h, w = m.shape
    cov = np.zeros((h, w), bool)
    if r["y0"] >= 0:
        cov[r["y0"]:r["y1"], r["x0"]:r["x1"]] = True
    gt = np.zeros((h, w), bool)
    if r["label"] == 1:
        g = cv2.imread(str(W / "data_stage2" / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST) > 128
    res = {}
    for name, (fn, kind) in VARIANTS.items():
        for t in tsets:
            b = fill(fn(m, cov, *t), m, cov, kind)
            res[(name, t)] = (int((b & gt).sum()), int(b.sum()))
    ti, to = tsets[0]
    b = fill(thr(m, cov, ti, to), m, cov, "global")
    ncc_gt = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)[0] - 1 if gt.any() else 0
    ncc_pr = cv2.connectedComponents(b.astype(np.uint8), connectivity=8)[0] - 1
    ys, xs = np.nonzero(gt)
    border = (min(ys.min(), xs.min(), h - 1 - ys.max(), w - 1 - xs.max()) / min(h, w)) if len(ys) else np.nan
    info = {"g": int(gt.sum()), "hw": h * w, "ncc_gt": ncc_gt, "ncc_pred": ncc_pr,
            "g_out": int((gt & ~cov).sum()), "border": border, "peak": int(m.max()),
            "fa_out_px": int((b & ~cov).sum())}
    return res, info


def aic(tp, p, g, hw, pos):
    d = (2 * tp / (p + g + 1e-6))[pos].mean()
    f = (p / hw >= 0.01)[~pos].mean()
    return 2 * d * (1 - f) / (d + 1 - f), d, f


def load(d, tsets, workers):
    idx = pd.read_csv(Path(d) / "index.csv")
    with Pool(workers) as pool:
        out = pool.map(work, [(d, r, tsets) for r in idx.to_dict("records")], chunksize=8)
    info = pd.DataFrame([o[1] for o in out])
    df = pd.concat([idx.reset_index(drop=True), info], axis=1)
    res = {k: np.array([o[0][k] for o in out]) for k in out[0][0]}
    return df, res


def eda(df, res, t, tag):
    pos = df["label"].values == 1
    tp, p = res[("base+fill", t)].T
    g, hw = df["g"].values, df["hw"].values
    df = df.assign(dice=2 * tp / (p + g + 1e-6), pred=p, fa=(p / hw >= 0.01))
    a, d, f = aic(tp, p, g, hw, pos)
    print(f"\n######## {tag}: base+fill @{t[0]:.2f}/{t[1]:.2f}  AIC {a:.4f}  dice {d:.4f}  fpr {f:.4f}")
    P = df[pos].copy()
    P["bucket"] = pd.cut(P["area_frac"], [0, .01, .03, .08, 1.1], right=False, labels=["<1%", "1-3%", "3-8%", ">=8%"])
    tab = P.pivot_table(index="source", columns="bucket", values="dice", aggfunc="mean", observed=False).round(3)
    tab["all"] = P.groupby("source")["dice"].mean().round(3)
    tab["n"] = P.groupby("source").size()
    print("dice by generator x edit area:\n" + tab.to_string())
    P["regions"] = np.where(P["ncc_gt"] >= 3, "3+", P["ncc_gt"].astype(str))
    print("dice by number of GT regions: " + "  ".join(f"{k}: {v['dice'].mean():.3f} (n {len(v)}, {len(v) / len(P):.0%})"
                                                         for k, v in P.groupby("regions")))
    big = np.maximum(P["orig_h"], P["orig_w"])
    P["orig"] = pd.cut(big, [0, 800, 1000, 1023, 1e9], labels=["<800", "800-999", "1000-1023", "1024+"])
    print("dice by original longer side: " + "  ".join(f"{k}: {v['dice'].mean():.3f} (n {len(v)})"
                                                         for k, v in P.groupby("orig", observed=True)))
    P["near_border"] = P["border"] < 0.05
    print("dice by edit touching the border (<5% of short side): " + "  ".join(
        f"{k}: {v['dice'].mean():.3f} (n {len(v)})" for k, v in P.groupby("near_border")))
    miss = P["dice"] < 0.1
    over = (P["pred"] > 2 * P["g"]) & (P["dice"] < 0.6) & ~miss
    under = (P["pred"] < 0.5 * P["g"]) & (P["dice"] < 0.6) & ~miss
    good = P["dice"] >= 0.8
    print(f"error types (edited frames): miss (dice<0.1) {miss.mean():.1%}, over-segmented {over.mean():.1%}, "
          f"under-segmented {under.mean():.1%}, mid {(~(miss | over | under | good)).mean():.1%}, good (>=0.8) "
          f"{good.mean():.1%}")
    print(f"  Dice lost per type (share of total 1-dice): miss {(1 - P['dice'])[miss].sum() / (1 - P['dice']).sum():.0%}, "
          f"over {(1 - P['dice'])[over].sum() / (1 - P['dice']).sum():.0%}, under "
          f"{(1 - P['dice'])[under].sum() / (1 - P['dice']).sum():.0%}")
    print("  misses by area: " + "  ".join(f"{k}: {v.mean():.1%}" for k, v in miss.groupby(P["area_frac"].lt(.01).map(
        {True: "<1%", False: ">=1%"}))))
    N = df[~pos]
    fa = N[N["fa"]]
    print(f"clean frames: {len(N)}, false alarms {len(fa)} ({len(fa) / len(N):.1%}); FA mask area median "
          f"{np.median(fa['pred'] / fa['hw']) if len(fa) else 0:.3f}, share of FA pixels outside the crop "
          f"{fa['fa_out_px'].sum() / max(fa['pred'].sum(), 1):.0%}, peak prob median {fa['peak'].median() / 255 if len(fa) else 0:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val", required=True)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--policy", type=float, nargs=2, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    tsets = [tuple(args.policy), (0.55, 0.75), (0.65, 0.75), (0.60, 0.65)]
    tables = {}
    for tag, d in (("stage2 val", args.val), ("test-like val", args.fit)):
        df, res = load(d, tsets, args.workers)
        eda(df, res, tsets[0], tag)
        pos = df["label"].values == 1
        tables[tag] = {k: aic(*v.T, df["g"].values, df["hw"].values, pos)[0] for k, v in res.items()}
    print("\n######## post-processing (AIC; every column = fixed thresholds, no tuning)")
    cols = [f"{tag[:4]} {t[0]:.2f}/{t[1]:.2f}" for tag in tables for t in tsets]
    print(f"{'variant':16s}" + "".join(f"{c:>15s}" for c in cols) + f"{'mean d':>9s}")
    base = np.array([tables[tag][("base+fill", t)] for tag in tables for t in tsets])
    for name in VARIANTS:
        v = np.array([tables[tag][(name, t)] for tag in tables for t in tsets])
        print(f"{name:16s}" + "".join(f"{x:15.4f}" for x in v) + f"{(v - base).mean():+9.4f}")


if __name__ == "__main__":
    main()
