"""Validation diagnostics and fixed Comet samples for the top-1 MoE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from .data import ManipulationDataset
from .moe import EXPERT_NAMES
from .tracking import CometTracker


def validation_slices(stats, best: dict, metadata: pd.DataFrame) -> dict[str, float]:
    """Report Dice by GT area and complete misses for error analysis."""
    threshold_index = int(np.argmin(np.abs(stats.thresholds - best["threshold"])))
    dice = stats.dice[:, threshold_index].copy()
    predicted_area = stats.area[:, threshold_index]
    suppressed = (
        (stats.cls_prob < best["cls_threshold"])
        | (predicted_area < best["min_area"])
    )
    dice[suppressed] = 0.0
    positive = stats.label > 0.5
    gt_area = pd.to_numeric(metadata["area_frac"], errors="coerce").fillna(0).to_numpy()
    buckets = (
        ("lt_1pct", 0.0, 0.01),
        ("1_3pct", 0.01, 0.03),
        ("3_8pct", 0.03, 0.08),
        ("8_16pct", 0.08, 0.16),
        ("16_30pct", 0.16, 0.30),
        ("gte_30pct", 0.30, float("inf")),
    )
    result: dict[str, float] = {}
    for name, lower, upper in buckets:
        selected = positive & (gt_area >= lower) & (gt_area < upper)
        if selected.any():
            result[f"dice_area/{name}"] = float(dice[selected].mean())
            result[f"count_area/{name}"] = int(selected.sum())
    if positive.any():
        result["diagnostics/complete_miss_rate"] = float((dice[positive] < 0.1).mean())
        result["diagnostics/median_dice"] = float(np.median(dice[positive]))
    return result


def select_fixed_samples(
    train_index: pd.DataFrame,
    validation_index: pd.DataFrame,
    samples_per_class: int,
    seed: int,
) -> list[dict]:
    """Select deterministic positive/negative train/calibration examples once."""
    if samples_per_class <= 0:
        return []
    result: list[dict] = []
    offsets = {
        ("train", "positive"): 0, ("train", "negative"): 1,
        ("calibration", "positive"): 2, ("calibration", "negative"): 3,
    }
    for split, table in (("train", train_index), ("calibration", validation_index)):
        for class_name, label in (("positive", 1), ("negative", 0)):
            candidates = table[table["label"] == label]
            official = candidates[candidates["kind"] == "stage1_neg"]
            if label == 0 and not official.empty:
                candidates = official
            if candidates.empty:
                print(f"Comet samples: no {split}/{class_name}", flush=True)
                continue
            positions = np.flatnonzero(table["label"].to_numpy() == label)
            if label == 0 and not official.empty:
                positions = np.flatnonzero(
                    (table["label"].to_numpy() == label)
                    & (table["kind"].to_numpy() == "stage1_neg")
                )
            rng = np.random.default_rng(seed + 10_000 * offsets[(split, class_name)])
            selected = rng.choice(
                positions, size=min(samples_per_class, len(positions)), replace=False
            )
            for number, position in enumerate(np.atleast_1d(selected), start=1):
                row = table.iloc[int(position)]
                suffix = f"_{number}" if samples_per_class > 1 else ""
                result.append({
                    "split": split,
                    "class": class_name,
                    "name": f"{split}/{class_name}{suffix}",
                    "dataset_index": int(position),
                    "img_path": str(row["img_path"]),
                    "kind": str(row["kind"]),
                    "label": int(row["label"]),
                })
    return result


def save_fixed_samples(samples: list[dict], log_dir: Path) -> None:
    (log_dir / "fixed_samples.json").write_text(
        json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _overlay(image: np.ndarray, mask: np.ndarray,
             color: tuple[int, int, int]) -> np.ndarray:
    output = image.copy()
    selected = mask.astype(bool)
    if selected.any():
        output[selected] = np.clip(
            output[selected].astype(np.float32) * 0.55
            + np.asarray(color, dtype=np.float32) * 0.45,
            0, 255,
        ).astype(np.uint8)
    return output


def _sample_panel(
    image: np.ndarray,
    gt: np.ndarray,
    prediction: np.ndarray,
    *,
    cls_probability: float,
    predicted_area: float,
    route: int,
    dice: float | None,
) -> Image.Image:
    panels = [
        image,
        _overlay(image, gt, (0, 220, 70)),
        _overlay(image, prediction, (255, 55, 55)),
    ]
    height, width = image.shape[:2]
    header = 42
    canvas = Image.new("RGB", (width * 3, height + header), "white")
    for column, panel in enumerate(panels):
        canvas.paste(Image.fromarray(panel), (column * width, header))
    draw = ImageDraw.Draw(canvas)
    titles = (
        "INPUT",
        "GT (green)",
        f"PRED expert={route} cls={cls_probability:.3f} area={predicted_area:.3f}"
        + (f" dice={dice:.3f}" if dice is not None else ""),
    )
    for column, title in enumerate(titles):
        draw.text((column * width + 8, 12), title, fill="black")
    return canvas


@torch.no_grad()
def log_fixed_samples(
    model: torch.nn.Module,
    datasets: dict[str, ManipulationDataset],
    samples: list[dict],
    tracker: CometTracker,
    *,
    device: str,
    amp_dtype: torch.dtype,
    channels_last: bool,
    epoch: int,
    best: dict,
) -> None:
    """Log identical hard-top1 examples every epoch for visual comparison."""
    if not tracker.enabled or not samples:
        return
    items = [datasets[sample["split"]][sample["dataset_index"]] for sample in samples]
    images = torch.stack([item["image"] for item in items]).to(device, non_blocking=True)
    forensic = torch.stack([item["forensic_image"] for item in items]).to(
        device, non_blocking=True
    )
    if channels_last:
        images = images.to(memory_format=torch.channels_last)
        forensic = forensic.to(memory_format=torch.channels_last)
    model.eval()
    with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
        mask_logits, cls_logits, routes = model(
            images, forensic_image=forensic, return_route=True
        )
    probabilities = torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0]
    class_probabilities = torch.sigmoid(cls_logits.float().flatten()).cpu().numpy()
    routes = routes.cpu().numpy()

    metrics: dict[str, float] = {}
    for sample, item, probability, cls_probability, route in zip(
            samples, items, probabilities, class_probabilities, routes):
        image = np.clip(
            item["image"].numpy().transpose(1, 2, 0) * 255, 0, 255
        ).astype(np.uint8)
        gt = item["mask"].numpy()[0] > 0.5
        raw_prediction = probability >= best["threshold"]
        raw_area = float(raw_prediction.mean())
        suppressed = (
            float(cls_probability) < best["cls_threshold"]
            or raw_area < best["min_area"]
        )
        prediction = np.zeros_like(raw_prediction) if suppressed else raw_prediction
        predicted_area = float(prediction.mean())
        dice = None
        if gt.any():
            dice = float(
                2 * (prediction & gt).sum() / (prediction.sum() + gt.sum() + 1e-6)
            )
        panel = _sample_panel(
            image, gt, prediction, cls_probability=float(cls_probability),
            predicted_area=predicted_area, route=int(route), dice=dice,
        )
        tracker.log_image(
            panel, name=f"fixed/{sample['name']}", step=epoch,
            metadata={
                "epoch": epoch,
                "split": sample["split"],
                "class": sample["class"],
                "img_path": sample["img_path"],
                "kind": sample["kind"],
                "expert": EXPERT_NAMES[int(route)],
                "threshold": float(best["threshold"]),
                "cls_threshold": float(best["cls_threshold"]),
                "min_area": float(best["min_area"]),
                "cls_probability": float(cls_probability),
                "raw_predicted_area": raw_area,
                "predicted_area": predicted_area,
                "suppressed": bool(suppressed),
                "dice": dice,
            },
        )
        prefix = "fixed_sample/" + sample["name"]
        metrics[f"{prefix}/cls_probability"] = float(cls_probability)
        metrics[f"{prefix}/predicted_area"] = predicted_area
        metrics[f"{prefix}/route"] = float(route)
        if dice is not None:
            metrics[f"{prefix}/dice"] = dice
        else:
            metrics[f"{prefix}/false_alarm"] = float(predicted_area >= 0.01)
    tracker.log_metrics(metrics, step=epoch, epoch=epoch)
