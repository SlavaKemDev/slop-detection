"""Shared data and manifest plumbing for the v7 pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from aic.bootstrap import ensure_dataset, find_train_root
from aic.index import build_index, describe_three_way_split, make_three_way_split
from aic.paths import ProjectPaths
from aic.prepare import prepare_index
from aic.sources import make_source


def resolve_data(config: dict) -> tuple[Path, Path]:
    paths, data = config["paths"], config["data"]
    image_root, index_path = data.get("image_root"), data.get("index")
    if image_root and index_path:
        return Path(image_root).expanduser().resolve(), Path(index_path).expanduser().resolve()
    if data.get("no_auto_data", False):
        raise ValueError("data.image_root and data.index are required in offline mode")
    project_paths = ProjectPaths.from_root(
        paths.get("project_root", "."), data=paths.get("data_root", "data")
    )
    project_paths.create()
    ensure_dataset(
        project_paths, ("train",),
        download_workers=int(data.get("download_workers", 12)),
        extract_workers=int(data.get("extract_workers", 8)),
    )
    root, _ = find_train_root(project_paths.raw)
    prepared = prepare_index(root, project_paths.index, int(data.get("prepare_workers", 8)))
    return root, prepared


def load_splits(config: dict):
    root, index_path = resolve_data(config)
    data = config["data"]
    index = build_index(
        index_path,
        use_src_negatives=not data.get("no_src_negatives", False),
        src_negative_limit=data.get("src_negative_limit"),
        seed=int(data.get("seed", 42)),
    )
    train, calibration, holdout = make_three_way_split(
        index,
        val_ratio=float(data.get("val_ratio", 0.06)),
        holdout_ratio=float(data.get("holdout_ratio", 0.06)),
        seed=int(data.get("seed", 42)),
        stage1_neg_val_ratio=float(data.get("stage1_neg_val_ratio", 0.20)),
        stage1_neg_holdout_ratio=float(data.get("stage1_neg_holdout_ratio", 0.20)),
        holdout_generators=data.get("holdout_generators"),
    )
    print(describe_three_way_split(train, calibration, holdout), flush=True)
    image_source = make_source(root)
    mask_root = data.get("mask_root")
    mask_source = make_source(mask_root) if mask_root else image_source
    return root, (train, calibration, holdout), image_source, mask_source


def save_splits(run_root: Path, train, calibration, holdout) -> None:
    split_root = run_root / "splits"
    split_root.mkdir(parents=True, exist_ok=True)
    train.to_csv(split_root / "train.csv", index=False)
    calibration.to_csv(split_root / "calibration.csv", index=False)
    holdout[["group"]].drop_duplicates().to_csv(
        split_root / "sealed_holdout_groups.csv", index=False
    )


def aligned_index_and_manifest(
    index: pd.DataFrame, path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align a split to exported rows, excluding unreadable images."""
    manifest = pd.read_csv(Path(path), low_memory=False)
    keys = ["img_path", "group"]
    for key in keys:
        if key not in manifest:
            raise ValueError(f"route manifest is missing {key}")
    if "p_small" not in manifest:
        raise ValueError("route manifest is missing p_small")
    split_keys = pd.MultiIndex.from_frame(index[keys].astype(str))
    manifest_keys = pd.MultiIndex.from_frame(manifest[keys].astype(str))
    if split_keys.has_duplicates or manifest_keys.has_duplicates:
        raise ValueError("split/manifest route keys must be unique")
    positions = split_keys.get_indexer(manifest_keys)
    if bool((positions < 0).any()):
        raise ValueError("route manifest contains rows outside the canonical split")
    aligned_index = index.iloc[positions].reset_index(drop=True)
    manifest = manifest.reset_index(drop=True)
    for key in keys:
        if not np.array_equal(
            aligned_index[key].astype(str).to_numpy(), manifest[key].astype(str).to_numpy()
        ):
            raise ValueError(f"route manifest order differs at {key}")
    skipped = len(index) - len(aligned_index)
    if skipped:
        print(f"route manifest excludes {skipped} unreadable rows", flush=True)
    return aligned_index, manifest
