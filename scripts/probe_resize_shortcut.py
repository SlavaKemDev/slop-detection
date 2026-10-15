"""Does the model use resize/size traces as a label shortcut? (stage2 val only, no test data)

Stage2 clean originals are all resized to multiples of 16, edits mostly are not. Each val original is
re-saved (JPEG q100 4:4:4 like the data) either at its own size or resized to the size of one of its own
edits; each val edit is re-saved at its own size or resized to its original's size (GT resized nearest).
If FPR/Dice move with the resize but not with the plain re-save, the model keys on resampling traces.

AIC_ROOT=<ws> python scripts/probe_resize_shortcut.py --single s2c.pth --roi-json evals/A512_B288c.json
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

W = Path(os.environ.get("AIC_ROOT", "/scratch/ws/aaturevich-aic"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import encoder_preprocessing  # noqa: E402
from aic.roi import GraphedSegmenter, _run, gate_score, load_segmenter, mask_from, roi_predict  # noqa: E402

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--single", required=True, help="full-frame checkpoint (its best.json thresholds)")
p.add_argument("--roi-json", required=True, help="eval_roi.py JSON (config + policies)")
p.add_argument("--policy", default="roi_gateAB")
p.add_argument("--max-pos", type=int, default=600)
args = p.parse_args()

root = W / "data_stage2"
index = pd.read_csv(W / "work_omp/meta/final_index.csv", low_memory=False)
s2v = index[(index["stage"] == "stage2") & (index["split"] == "val")]
size_of = {}


def size(path):
    if path not in size_of:
        with Image.open(root / path) as im:
            size_of[path] = im.size
    return size_of[path]


def resave(img, wh=None):
    """RGB uint8 -> optional resize (PIL bicubic) -> JPEG q100 4:4:4 -> decoded RGB uint8."""
    im = Image.fromarray(img)
    if wh is not None and wh != im.size:
        im = im.resize(wh, Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=100, subsampling=0)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


# single full-frame model
single, s_size, _, s_args = load_segmenter(args.single)
single = GraphedSegmenter(single, s_size)
s_best = json.loads((Path(args.single).parent / "best.json").read_text())
interp = encoder_preprocessing(s_args["encoder"])["interpolation"]
# ROI pipeline exactly as validated
summary = json.loads(Path(args.roi_json).read_text())
cfg, pol = summary["config"], summary[args.policy]
gate_kind = {"roi_gateA": "A", "roi_gateB": "B", "roi_gateAB": "AB"}[args.policy.removesuffix("_safe")]
A, SA, _, _ = load_segmenter(cfg["a"])
A = GraphedSegmenter(A, SA)
models = {}
for b in cfg["b"]:
    if b not in models:
        m, s, _, _ = load_segmenter(b)
        models[b] = (GraphedSegmenter(m, s), s)
crops = [models[b] for b in cfg["b"]]


def predict(img):
    h, w = img.shape[:2]
    prob, cls = _run(single, cv2.resize(img, (s_size, s_size), interpolation=interp))
    prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    m_single = (prob >= s_best["threshold"]) if cls >= s_best["cls_threshold"] else np.zeros((h, w), bool)
    pa, roi, ca, cb, cov = roi_predict(img, A, SA, crops, interp, select=cfg["select"], fuse=cfg["fuse"])
    m_roi = mask_from(roi, cov, pol["mask_t"], pol["mask_t_out"])
    if gate_score(gate_kind, ca, cb) < pol["cls_t"]:
        m_roi[:] = False
    return {"single": m_single, "roi": m_roi}


res = []
# negatives: each val original at own size vs at the size of one of its edits
for orig, rows in s2v[s2v["orgl_img_path"].notna()].groupby("orgl_img_path"):
    img = np.asarray(Image.open(root / orig).convert("RGB"))
    target = size(rows["chng_img_path"].iloc[0])
    for variant, out in (("as_is", img), ("resave", resave(img)), ("to_edit_size", resave(img, target))):
        for model, m in predict(out).items():
            res.append({"kind": "neg", "variant": variant, "model": model, "fa": m.mean() >= 0.01,
                        "mod16": out.shape[0] % 16 == 0 and out.shape[1] % 16 == 0})
# positives: each val edit at own size vs at its original's size
pos = s2v[s2v["orgl_img_path"].notna()].sample(min(args.max_pos, len(s2v)), random_state=0)
for r in pos.itertuples(index=False):
    img = np.asarray(Image.open(root / r.chng_img_path).convert("RGB"))
    gt = np.asarray(Image.open(root / r.gt_path).convert("L")) > 128
    target = size(r.orgl_img_path)
    for variant, out in (("as_is", img), ("resave", resave(img)), ("to_orig_size", resave(img, target))):
        g = cv2.resize(gt.astype(np.uint8), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        for model, m in predict(out).items():
            res.append({"kind": "pos", "variant": variant, "model": model,
                        "dice": 2 * (m & g).sum() / (m.sum() + g.sum() + 1e-6),
                        "mod16": out.shape[0] % 16 == 0 and out.shape[1] % 16 == 0})
df = pd.DataFrame(res)
# object columns of numpy bools (NaN for the other kind) average wrongly in pandas: count as ints
for col in ("fa", "mod16"):
    df[col] = df[col].map({True: 1, False: 0}).astype(float)
neg = df[df.kind == "neg"].groupby(["model", "variant"]).agg(fpr=("fa", "mean"), n=("fa", "size"),
                                                             mod16=("mod16", "mean"))
posr = df[df.kind == "pos"].groupby(["model", "variant"]).agg(dice=("dice", "mean"), n=("dice", "size"),
                                                              miss=("dice", lambda d: (d < 0.1).mean()),
                                                              mod16=("mod16", "mean"))
print(neg.round(4).to_string())
print(posr.round(4).to_string())
df.to_csv(W / "work_omp/probe_resize_shortcut.csv", index=False)
