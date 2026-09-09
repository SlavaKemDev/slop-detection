"""Export deterministic scout probabilities for every canonical split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aic.data import RouterDataset, encoder_preprocessing
from aic.engine import seed_worker, tqdm
from .common import load_splits, save_splits
from .model import build_scout
from .training import device_and_amp


def choose_route_threshold(
    probabilities: np.ndarray, requested: float, min_fraction: float
) -> float:
    """Clamp the train-derived threshold so neither expert is starved.

    The threshold is selected once from the training predictions and then
    frozen for calibration, holdout and deployment. No labels are consulted.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 1 or not len(probabilities):
        raise ValueError("route probabilities must be a non-empty vector")
    if not np.isfinite(probabilities).all():
        raise ValueError("route probabilities contain non-finite values")
    if not 0.0 <= requested <= 1.0:
        raise ValueError("small_threshold must be in [0, 1]")
    if not 0.0 <= min_fraction < 0.5:
        raise ValueError("min_route_fraction must be in [0, 0.5)")
    if min_fraction == 0.0 or len(probabilities) < 2:
        return requested
    lower = float(np.quantile(probabilities, min_fraction))
    upper = float(np.quantile(probabilities, 1.0 - min_fraction))
    return float(np.clip(requested, lower, upper))


@torch.no_grad()
def _predict(model, loader, device: str, amp_dtype, channels_last: bool):
    rows: list[dict] = []
    skipped: list[int] = []
    model.eval()
    for batch in tqdm(loader, desc="export scout routes", leave=False):
        valid = batch.get("valid", torch.ones(len(batch["index"]), dtype=torch.bool)).bool()
        skipped.extend(int(value) for value in batch["index"][~valid].tolist())
        if not bool(valid.any()):
            continue
        image = batch["image"][valid].to(device, non_blocking=True)
        dataset_indices = batch["index"][valid].tolist()
        forensic = image
        if channels_last:
            image = image.to(memory_format=torch.channels_last)
            forensic = forensic.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            output = model.forward_all(image, forensic)
        route_probability = torch.softmax(output.route_logits.float(), dim=1)[:, 1].cpu()
        fake_probability = torch.sigmoid(output.fake_logits.float()).flatten().cpu()
        area_probability = torch.softmax(output.area_logits.float(), dim=1).cpu()
        for local, dataset_index in enumerate(dataset_indices):
            rows.append({
                "dataset_index": int(dataset_index),
                "p_small": float(route_probability[local]),
                "p_fake": float(fake_probability[local]),
                "predicted_area_class": int(area_probability[local].argmax()),
                **{f"p_area_{index}": float(value)
                   for index, value in enumerate(area_probability[local].tolist())},
            })
    predictions = pd.DataFrame(rows).sort_values("dataset_index").reset_index(drop=True)
    return predictions, sorted(skipped)


def run(config: dict) -> Path:
    run_root = Path(config["paths"]["run_root"]).expanduser().resolve()
    checkpoint_path = run_root / "scout" / "best.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_scout(**checkpoint["model_config"])
    use_ema = bool(config["routing"].get("use_ema", True))
    model.load_state_dict(checkpoint.get("ema") if use_ema and checkpoint.get("ema") else checkpoint["model"])
    device, amp_dtype = device_and_amp()
    model = model.to(device)
    channels_last = bool(config["routing"].get("channels_last", True))
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    _, splits, image_source, mask_source = load_splits(config)
    save_splits(run_root, *splits)
    size = int(checkpoint["size"])
    preprocessing = encoder_preprocessing(checkpoint["model_config"]["encoder"])
    route_root = run_root / "manifests"
    route_root.mkdir(parents=True, exist_ok=True)
    workers = int(config["routing"].get("num_workers", 8))
    requested_threshold = float(config["routing"].get("small_threshold", 0.5))
    min_fraction = float(config["routing"].get("min_route_fraction", 0.05))
    manifests: dict[str, pd.DataFrame] = {}
    for name, index in zip(("train", "calibration", "holdout"), splits):
        dataset = RouterDataset(
            index, image_source, mask_source, size=size, train=False,
            augmentation_size=None, seed=int(config["data"].get("seed", 42)),
            interpolation=preprocessing["interpolation"],
        )
        loader = DataLoader(
            dataset, batch_size=int(config["routing"].get("batch_size", 32)),
            shuffle=False, num_workers=workers, pin_memory=True,
            persistent_workers=workers > 0, worker_init_fn=seed_worker,
        )
        predictions, skipped = _predict(model, loader, device, amp_dtype, channels_last)
        manifest = index.iloc[predictions["dataset_index"].to_numpy()][
            ["img_path", "group", "label", "kind", "area_frac"]
        ].reset_index(drop=True)
        for column in predictions:
            if column != "dataset_index":
                manifest[column] = predictions[column].to_numpy()
        manifests[name] = manifest
        if skipped:
            skipped_rows = index.iloc[skipped][
                ["img_path", "group", "label", "kind", "area_frac"]
            ].copy()
            skipped_rows["reason"] = "unreadable_image"
            skipped_path = route_root / f"skipped_{name}.csv"
            skipped_rows.to_csv(skipped_path, index=False)
            print(f"{name}: skipped {len(skipped)} unreadable rows -> {skipped_path}", flush=True)

    threshold = choose_route_threshold(
        manifests["train"]["p_small"].to_numpy(), requested_threshold, min_fraction
    )
    metadata = {
        "requested_threshold": requested_threshold,
        "effective_threshold": threshold,
        "min_route_fraction": min_fraction,
        "threshold_source": "unlabelled_train_probability_quantiles",
    }
    (route_root / "routing.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    for name, manifest in manifests.items():
        manifest["predicted_route"] = (manifest["p_small"] > threshold).astype(int)
        path = route_root / f"{name}.csv"
        manifest.to_csv(path, index=False)
        print(f"{name}: {manifest['predicted_route'].value_counts().to_dict()} -> {path}", flush=True)
    return route_root
