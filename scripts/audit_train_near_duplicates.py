"""CPU-only nearest-photo audit of allowed train originals; no test or model use.

dHash proximity is not proof of identity or leakage. Review pairs manually;
this script never changes groups, folds, training weights or thresholds.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_originals(index_path, expected_sha):
    if sha256(index_path) != expected_sha:
        raise ValueError("Manifest SHA256 differs from the fixed training manifest")
    index = pd.read_csv(index_path, keep_default_na=False)
    if not set(index.stage).issubset({"stage1", "stage2"}) or not set(index.split).issubset({"train", "val"}):
        raise ValueError("Only allowed stage1/stage2 train folds are accepted")
    if index.groupby("group").split.nunique().max() > 1:
        raise ValueError("Manifest groups cross folds")
    paths = index[index.kind.eq("src_neg") & index.label.eq(0)].copy()
    for value in paths.img_path:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError(f"Unsafe original path: {value}")
    hash_path = index_path.with_name("original_hashes.csv")
    hashes = pd.read_csv(hash_path, keep_default_na=False)
    paths = paths.merge(hashes[["img_path", "group", "split", "pixel_sha256"]],
                        on=["img_path", "group", "split"], how="left", validate="one_to_one")
    if paths.pixel_sha256.isna().any():
        raise ValueError("Original hash audit does not match the manifest")
    if paths.groupby("pixel_sha256").split.nunique().max() > 1:
        raise ValueError("Exact original RGB hashes cross folds")
    train = paths[paths.split.eq("train")].sort_values("img_path").drop_duplicates("pixel_sha256")
    val = paths[paths.stage.eq("stage2") & paths.split.eq("val")].sort_values(["group", "img_path"]).drop_duplicates("group")
    if train.empty or val.empty:
        raise ValueError("Need train originals and stage2 validation scenes")
    chosen = np.random.default_rng(42).choice(len(val), min(64, len(val)), replace=False)
    return train.reset_index(drop=True), val.iloc[chosen].reset_index(drop=True), len(val), hash_path


def dhash(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((33, 32), Image.Resampling.LANCZOS))
    return np.packbits((gray[:, 1:] > gray[:, :-1]).reshape(-1))


def nearest(query, candidates):
    best_distance, best_index = 1025, -1
    for start in range(0, len(candidates), 2048):
        xor = np.bitwise_xor(candidates[start:start + 2048], query)
        distances = np.unpackbits(xor, axis=1).sum(axis=1)
        local = int(distances.argmin())
        if int(distances[local]) < best_distance:
            best_distance, best_index = int(distances[local]), start + local
    return best_index, best_distance


def contact_sheet(pairs, data, destination):
    top = pairs.sort_values(["distance", "val_path"]).head(8)
    sheet = Image.new("RGB", (520, 215 * len(top)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(top.itertuples(index=False)):
        draw.text((5, i * 215 + 3), f"val {row.val_group} | train {row.train_group} | d={row.distance}/1024", fill="black")
        for x, path in ((5, row.val_path), (265, row.train_path)):
            with Image.open(data / path) as image:
                tile = ImageOps.pad(image.convert("RGB"), (250, 190), method=Image.Resampling.LANCZOS)
            sheet.paste(tile, (x, i * 215 + 21))
    for quality in (85, 75, 65, 55, 45, 35):
        stream = io.BytesIO()
        sheet.save(stream, format="JPEG", quality=quality, optimize=True)
        if stream.tell() <= 500_000:
            destination.write_bytes(stream.getvalue())
            return
    raise ValueError("Contact sheet exceeds the 500KB output cap")


def audit(data, index_path, expected_sha, out):
    train, val, eligible, hash_path = select_originals(index_path, expected_sha)
    out.mkdir(parents=True, exist_ok=True)
    outputs = [out / name for name in ("nearest_pairs.csv", "audit.json", "closest_pairs.jpg")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Use a new output directory; existing audit will not be overwritten")
    descriptors = np.stack([dhash(data / path) for path in train.img_path])
    rows = []
    for row in val.itertuples(index=False):
        position, distance = nearest(dhash(data / row.img_path), descriptors)
        candidate = train.iloc[position]
        rows.append({"val_path": row.img_path, "train_path": candidate.img_path, "distance": distance,
                     "val_group": row.group, "train_group": candidate.group,
                     "val_split": "val", "train_split": "train", "train_stage": candidate.stage,
                     "val_pixel_sha256": row.pixel_sha256, "train_pixel_sha256": candidate.pixel_sha256})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(outputs[0], index=False)
    contact_sheet(pairs, data, outputs[2])
    summary = {"manifest_sha256": expected_sha, "original_hashes_sha256": sha256(hash_path), "seed": 42,
               "train_unique_rgb": len(train), "val_eligible_scenes": eligible, "val_sampled_scenes": len(val),
               "dhash_bits": 1024, "resize": "Pillow LANCZOS grayscale 33x32, horizontal differences",
               "distance_min_median_max": [int(pairs.distance.min()), float(pairs.distance.median()), int(pairs.distance.max())],
               "nearest_pairs_sha256": sha256(outputs[0]), "contact_sheet_sha256": sha256(outputs[2]),
               "contact_sheet_bytes": outputs[2].stat().st_size,
               "limitation": "Nearest dHash is not proof of identity or leakage; manual review only. No automatic threshold or training decisions."}
    outputs[1].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.data, args.index, args.manifest_sha256, args.out), indent=2))


if __name__ == "__main__":
    main()
