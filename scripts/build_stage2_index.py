"""Build the aic training table for stage1+stage2 with the team's fixed grouped split.

Input ``--rows`` is ``all_rows.csv`` from ``scripts/prepare_final_data.py`` (metadata-only
run is enough; its ``split_sha256`` must be the team value). Stage2 paths there are HF
paths; they are mapped to the extracted original ZIP by file name. Stage1 metadata
(``is_neg``/``area_frac``/``source``) comes from the historical ``train_full.csv``.

Output is a stage1-style table understood by ``aic.index.build_index`` plus the columns
``group``, ``split`` (train/val/drop) and ``stage``. Validation keeps every stage2 val
row and only the official stage1 negatives of val; other stage1 val rows are ``drop``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

TEAM_SPLIT_SHA256 = "c6a0ca640a9082437be5f58166c8ffd8f9829807a3fe3210bd080454d7560599"


def stage2_family(name: str) -> str:
    for family in ("flux1filldev", "flux1dev"):
        if family in name:
            return family
    return "ps" if "_ps_" in name else "stage2"


def mask_area(path: Path) -> float:
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return float((mask > 128).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", required=True, help="all_rows.csv of prepare_final_data.py")
    p.add_argument("--manifest", required=True, help="manifest.json next to all_rows.csv")
    p.add_argument("--stage1-meta", required=True, help="historical stage1 train_full.csv")
    p.add_argument("--stage2-root", required=True, help="dir containing the extracted stage2/ tree")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    if manifest["split_sha256"] != TEAM_SPLIT_SHA256:
        raise SystemExit(f"split differs from the team split: {manifest['split_sha256']}")
    rows = pd.read_csv(args.rows, dtype=str).fillna("")

    # Stage1: metadata join on the edited image path, which is identical in both tables.
    meta = pd.read_csv(args.stage1_meta, low_memory=False)
    s1 = rows[rows["stage"] == "stage1"].merge(
        meta[["chng_img_path", "is_neg", "area_frac", "source"]], on="chng_img_path",
        how="left", validate="one_to_one")
    if s1["is_neg"].isna().any():
        raise SystemExit(f"{int(s1['is_neg'].isna().sum())} stage1 rows missing in --stage1-meta")
    s1["is_neg"] = s1["is_neg"].astype(str).str.lower().eq("true")
    s1.loc[(s1["split"] == "val") & ~s1["is_neg"], "split"] = "drop"

    # Stage2: HF path -> extracted ZIP path by unique file name.
    root = Path(args.stage2_root)
    by_name: dict[str, str] = {}
    for dirpath, _, files in os.walk(root / "stage2"):
        for name in files:
            rel = str(Path(dirpath, name).relative_to(root))
            if name in by_name:
                raise SystemExit(f"duplicate stage2 file name: {name}")
            by_name[name] = rel
    s2 = rows[rows["stage"] == "stage2"].copy()
    for column in ("orgl_img_path", "chng_img_path", "gt_path"):
        s2[column] = [by_name[Path(v).name] if v else "" for v in s2[column]]
    masks = sorted(set(s2["gt_path"]))
    with ThreadPoolExecutor(args.workers) as pool:
        areas = dict(zip(masks, pool.map(lambda m: mask_area(root / m), masks)))
    s2["area_frac"] = s2["gt_path"].map(areas)
    s2["is_neg"] = s2["area_frac"].eq(0)
    s2["source"] = [stage2_family(Path(v).name) for v in s2["chng_img_path"]]

    columns = ["orgl_img_path", "chng_img_path", "gt_path", "is_neg", "area_frac",
               "source", "group", "split", "stage"]
    table = pd.concat([s1[columns], s2[columns]], ignore_index=True)
    mixed = table.groupby("group")["split"].agg(lambda s: "train" in set(s) and s.nunique() > 1)
    if mixed.any():
        raise SystemExit(f"group leakage: {int(mixed.sum())} groups mix train and held-out rows")
    table.to_csv(args.out, index=False)
    summary = {
        "out_sha256": hashlib.sha256(Path(args.out).read_bytes()).hexdigest(),
        "team_split_sha256": TEAM_SPLIT_SHA256,
        "rows": table.groupby(["stage", "split"]).size().to_dict(),
        "stage2_empty_masks": int(s2["is_neg"].sum()),
        "stage2_area_quantiles": s2.drop_duplicates("gt_path")["area_frac"]
        .quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(5).to_dict(),
    }
    summary["rows"] = {f"{k[0]}/{k[1]}": int(v) for k, v in summary["rows"].items()}
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
