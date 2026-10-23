"""Mine hard clean negatives: run an ROI pair (as deployed, thresholds from an eval_roi JSON, no gate) over clean TRAIN
frames in the test-like form (longer side 1024 +-12 px, q100, as eval_roi --fit-1024) and record the predicted area.
A frame with area >= 1% is a false alarm under the metric = hard negative.

Clean frames: unique train originals of stage2 and stage1 (stage1 src re-encoded q95 -> q100 as in aic.index),
official stage1 negatives, and nanobanana originals under <data_stage2>/nano/src (if fetched). Val groups excluded.
python scripts/mine_negatives.py --a A.pth --b B.pth --policy-json evals/x.json --shard 0 --nshards 4 --out mined_0.csv
"""
import argparse
import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

W = Path(os.environ.get("AIC_ROOT", "/scratch/ws/aaturevich-aic"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import encoder_preprocessing, recompress  # noqa: E402
from aic.roi import GraphedSegmenter, load_segmenter, mask_from, roi_predict  # noqa: E402
from aic.sources import make_source  # noqa: E402


def fit_1024(img, seed):
    """Same test-like transform as scripts/eval_roi.py --fit-1024."""
    h, w = img.shape[:2]
    s, j = 1024 / max(h, w), int(np.random.default_rng(seed).integers(-12, 13))
    nw, nh = (1024, min(1024, round(h * s) + j)) if w >= h else (min(1024, round(w * s) + j), 1024)
    return recompress(cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC), 100)


def clean_frames():
    ix = pd.read_csv(W / "work_omp/meta/final_index.csv", low_memory=False)
    tr = ix[ix["split"] == "train"]
    src = tr[tr["orgl_img_path"].notna()].drop_duplicates("orgl_img_path")
    rows = [pd.DataFrame({"path": src["orgl_img_path"], "stage": src["stage"], "group": src["group"],
                          "kind": src["stage"] + "_src", "recompress": np.where(src["stage"] == "stage1", 100, 0)})]
    neg = tr[tr["is_neg"].astype(bool)]
    rows.append(pd.DataFrame({"path": neg["chng_img_path"], "stage": neg["stage"], "group": neg["group"],
                              "kind": "stage1_neg", "recompress": 0}))
    nano = sorted((W / "data_stage2/nano/src").glob("*.jpg"))
    rows.append(pd.DataFrame({"path": [f"nano/src/{p.name}" for p in nano], "stage": "nano",
                              "group": [f"nanosrc:{p.stem}" for p in nano], "kind": "nano_src", "recompress": 0}))
    return pd.concat(rows, ignore_index=True).drop_duplicates("path").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--policy-json", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    import json
    pol = json.load(open(args.policy_json))["roi_gateA_nogate"]
    A, SA, _, sa = load_segmenter(args.a)
    B, SB, _, _ = load_segmenter(args.b)
    A, crops = GraphedSegmenter(A, SA), [(GraphedSegmenter(B, SB), SB)]
    interp = encoder_preprocessing(sa["encoder"])["interpolation"]
    frames = clean_frames()
    frames = frames.iloc[args.shard::args.nshards]
    source = make_source(f"multi:{W}/data_native,{W}/data_stage2")
    out = []
    for n, r in enumerate(frames.itertuples()):
        try:
            img = np.asarray(Image.open(io.BytesIO(source.read(r.path))).convert("RGB"))
        except Exception as exc:  # noqa: BLE001 - a missing file is reported, not fatal
            print("skip", r.path, exc, flush=True)
            continue
        if r.recompress:
            img = recompress(img, int(r.recompress))
        img = fit_1024(img, r.Index)
        pa, roi, ca, cb, cov = roi_predict(img, A, SA, crops, interp, select="mass", fuse="replace")
        m = mask_from(roi, cov, pol["mask_t"], pol["mask_t_out"])
        out.append({"path": r.path, "stage": r.stage, "group": r.group, "kind": r.kind, "recompress": r.recompress,
                    "area": float(m.mean()), "peak": float(roi.max())})
        if n % 1000 == 0:
            print(n, len(frames), flush=True)
    df = pd.DataFrame(out)
    df.to_csv(args.out, index=False)
    print(df.groupby("kind").agg(n=("area", "size"), fa=("area", lambda a: float((a >= 0.01).mean()))).to_string())


if __name__ == "__main__":
    main()
