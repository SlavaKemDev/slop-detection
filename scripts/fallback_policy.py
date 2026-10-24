"""Metric-aware decoding headroom on an eval_roi.py --out npz (stage2 val or --fit-1024 test-like val).

The metric counts a clean frame as a false alarm only when the predicted area is >= 1%, while an empty prediction
on an edited frame scores Dice 0. So a mask of the top-k fused-probability pixels with k < 1% of the frame costs
nothing on clean frames and can score on edited ones. Policies (no gate, thresholds t_in / t_out as in eval_roi):
  base          thresholded mask
  fill_k        base, but an EMPTY base mask is replaced by the top-k blob
  floor_k       base, but any base mask smaller than k is replaced by the top-k blob
  cap_k@tau     base, but a base mask >= 1% on a frame with peak probability < tau is shrunk to the top-k blob
  floor+cap     both
python scripts/fallback_policy.py evals/fb_scA_scB.npz [evals/fb_fit_scA_scB.npz ...]
"""
import sys

import numpy as np

TAUS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def evaluate(z, ti, to, k, mode, tau=None):
    pos, hw, g = z["pos"], z["hw"].astype(float), z["g"].astype(float)
    tp = (z["tp_in"][:, ti] + z["tp_out"][:, to]).astype(float)
    pr = (z["p_in"][:, ti] + z["p_out"][:, to]).astype(float)
    if k is not None:
        nk = np.maximum(1, (z["topk"][k] * hw).astype(int)).astype(float)
        tk = z["tp_k"][:, k].astype(float)
        swap = np.zeros(len(pr), bool)
        if mode in ("fill",):
            swap |= pr == 0
        if mode in ("floor", "floor+cap"):
            swap |= pr < nk
        if mode in ("cap", "floor+cap"):
            swap |= (pr / hw >= 0.01) & (z["peak"] < tau)
        tp, pr = np.where(swap, tk, tp), np.where(swap, nk, pr)
    dice = (2 * tp / (pr + g + 1e-6))[pos].mean()
    fpr = (pr / hw >= 0.01)[~pos].mean()
    return 2 * dice * (1 - fpr) / (dice + 1 - fpr), dice, fpr


def best(z, k, mode, tau=None):
    grid = [(evaluate(z, ti, to, k, mode, tau), ti, to) for ti in range(len(z["t_in"])) for to in range(len(z["t_out"]))]
    (a, d, f), ti, to = max(grid, key=lambda x: x[0][0])
    return a, d, f, z["t_in"][ti], z["t_out"][to]


def main():
    for path in sys.argv[1:]:
        z = np.load(path)
        print(f"== {path}: {int(z['pos'].sum())} edited, {int((~z['pos']).sum())} clean; topk {list(z['topk'])}")
        rows = [("base", None, "base", None)]
        for k in range(len(z["topk"])):
            rows += [(f"fill_{z['topk'][k]:.4f}", k, "fill", None), (f"floor_{z['topk'][k]:.4f}", k, "floor", None)]
            rows += [(f"cap_{z['topk'][k]:.4f}@{t}", k, "cap", t) for t in TAUS]
            rows += [(f"floor+cap_{z['topk'][k]:.4f}@{t}", k, "floor+cap", t) for t in TAUS]
        res = [(name, *best(z, k, mode, tau)) for name, k, mode, tau in rows]
        base = res[0][1]
        for name, a, d, f, t1, t2 in sorted(res, key=lambda r: -r[1])[:12] + [res[0]]:
            print(f"  {name:22s} AIC {a:.4f} ({a - base:+.4f})  dice {d:.4f}  fpr {f:.4f}  t {t1:.2f}/{t2:.2f}")
        pos = z["pos"]
        empty = (z["p_in"][:, 7] + z["p_out"][:, 6] == 0)  # at .65/.60 for a quick look
        print(f"  edited frames with an empty mask at .65/.60: {empty[pos].mean():.3f}; clean frames empty: {empty[~pos].mean():.3f}")


if __name__ == "__main__":
    main()
