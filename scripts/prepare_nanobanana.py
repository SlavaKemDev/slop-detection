"""Turn the allowed main-stage nanobanana pairs into labelled training rows (pseudo masks from |src - img|).

Reads the ZIP directly (no extraction), writes the edited image bytes unchanged plus a PNG pseudo mask,
and appends rows (stage "nano", split "train", own groups) to a copy of the training index.
Mask derivation follows the stage1 calibration (median Dice 0.966 against real GT, n=400): max-channel
absolute difference, 7px blur, threshold 12, morphological close/open 9px, components < 0.5% dropped;
pairs with mask area outside 0.5%..60% are skipped. Nanobanana sources are never used as clean
negatives here: a Gemini edit can touch the whole frame, so "src" is not a guaranteed clean twin.

python scripts/prepare_nanobanana.py --zip nanobanana.zip --out <data root> \
    --index final_index.csv final_index_holdout_ps.csv [--repeat 3]   # writes <index>_nano.csv each
"""
import argparse
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ZIP = None


def _init(path):
    global ZIP
    ZIP = zipfile.ZipFile(path)


def _member(name):
    return name if name in ZIP.NameToInfo else "nanobanana/" + name


def derive_mask(src, chg):
    if src.shape[:2] != chg.shape[:2]:
        chg = cv2.resize(chg, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
    diff = np.abs(src.astype(np.int16) - chg.astype(np.int16)).max(axis=2).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (7, 7), 0)
    mask = (diff > 12).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.005 * mask.size
    return keep[labels]


def process(args):
    i, src_path, chg_path, out = args
    try:
        chg_raw = ZIP.read(_member(chg_path))
        src = np.asarray(Image.open(io.BytesIO(ZIP.read(_member(src_path)))).convert("RGB"))
        chg = np.asarray(Image.open(io.BytesIO(chg_raw)).convert("RGB"))
        mask = derive_mask(src, chg)
        if mask.shape != chg.shape[:2]:  # mask lives in the edited frame
            mask = cv2.resize(mask.astype(np.uint8), (chg.shape[1], chg.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        area = float(mask.mean())
        if not 0.005 <= area <= 0.6:
            return None
        stem = f"{i:06d}"
        img_rel, mask_rel = f"nano/img/{stem}{Path(chg_path).suffix}", f"nano/mask/{stem}.png"
        (Path(out) / img_rel).write_bytes(chg_raw)
        Image.fromarray(mask.astype(np.uint8) * 255).save(Path(out) / mask_rel)
        return {"orgl_img_path": "", "chng_img_path": img_rel, "gt_path": mask_rel, "is_neg": False,
                "area_frac": area, "source": "nanobanana", "group": f"nano:{stem}", "split": "train",
                "stage": "nano"}
    except Exception as exc:  # noqa: BLE001 - a few broken pairs must not stop the batch
        print("skip", chg_path, type(exc).__name__, exc, flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", required=True)
    p.add_argument("--out", required=True, help="data root that will hold nano/img and nano/mask")
    p.add_argument("--index", nargs="+", required=True, help="training index CSV(s) to extend")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--repeat", type=int, default=3,
                   help="rows per pair: the sampler shares non-stage2 mass by row count with stage1")
    args = p.parse_args()
    out = Path(args.out)
    (out / "nano/img").mkdir(parents=True, exist_ok=True)
    (out / "nano/mask").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as z:
        csv_name = next(n for n in z.namelist() if n.endswith("pico_nanobanana.csv"))
        pairs = pd.read_csv(io.BytesIO(z.read(csv_name)))
    jobs = [(i, r.orgl_img_path, r.chng_img_path, str(out)) for i, r in enumerate(pairs.itertuples(index=False))]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.zip,)) as pool:
        rows = [r for r in pool.map(process, jobs, chunksize=32) if r is not None]
    nano = pd.DataFrame(rows)
    print(f"{len(pairs)} pairs -> {len(nano)} usable; area quantiles",
          nano["area_frac"].quantile([.05, .5, .95]).round(4).to_dict(), flush=True)
    for path in args.index:
        index = pd.read_csv(path, low_memory=False)
        target = Path(path).with_name(Path(path).stem + "_nano.csv")
        pd.concat([index] + [nano] * args.repeat, ignore_index=True).to_csv(target, index=False)
        print("wrote", target, flush=True)


if __name__ == "__main__":
    main()
