"""Инференс на тесте и сборка submission.zip.

Пороги берутся из ``best.json``, посчитанного на валидации: бинаризация маски,
порог классификационной головы и подавление по минимальной площади. Маска
возвращается в исходное разрешение изображения — этого требует формат сабмита.
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm as _tqdm

from .data import TestDataset
from .engine import expert_mask_thresholds
from .model import build_model
from .sources import make_source


def tqdm(*args, **kwargs):
    """tqdm, молчащий вне терминала — иначе логи Kaggle тонут в прогресс-баре."""
    import sys

    kwargs.setdefault("disable", not sys.stderr.isatty())
    kwargs.setdefault("mininterval", 5.0)
    return _tqdm(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="папка или локальный .zip с тестом")
    p.add_argument("--test-csv", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="submission")
    p.add_argument("--path-prefix", default="test_stage1/",
                   help="префикс архива перед путями из test.csv")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--cls-threshold", type=float, default=None)
    p.add_argument("--min-area", type=float, default=None)
    p.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--zip", action="store_true", help="упаковать результат в submission.zip")
    return p.parse_args()


def load_inference(ckpt: dict, device: str, use_ema: bool = True, *, threshold=None,
                   cls_threshold=None, min_area=None) -> tuple:
    """Restore submission weights and policy without fetching pretrained weights."""
    saved = ckpt["args"]
    best = ckpt.get("best", {})
    config = dict(size=saved.get("size"),
                  expert_thresholds=expert_mask_thresholds(best, saved.get("num_experts", 1), threshold),
                  threshold=threshold if threshold is not None else best.get("threshold", .5),
                  cls_threshold=cls_threshold if cls_threshold is not None else best.get("cls_threshold", 0.),
                  min_area=min_area if min_area is not None else best.get("min_area", 0.),
                  channels_last=saved.get("channels_last", False),
                  amp_dtype=torch.bfloat16 if ckpt.get("amp_dtype") == "bfloat16" else torch.float16)
    model = build_model(
        encoder=saved["encoder"], decoder=saved["decoder"],
        encoder_weights=None, use_forensic_stem=not saved["no_forensic_stem"],
        num_experts=saved.get("num_experts", 1),
        encoder_normalization=saved.get("encoder_normalization", False),
        forensic_fusion=saved.get("forensic_fusion", False),
    )
    state = ckpt["ema"] if (use_ema and ckpt.get("ema")) else ckpt["model"]
    model.load_state_dict(state)
    model = model.to(device).eval()
    if config["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    return model, config


@torch.no_grad()
def infer_batch(model, images: torch.Tensor, config: dict, device: str) -> tuple:
    """The same transfer, precision, RGB routing and sigmoid as CLI inference."""
    images = images.to(device, non_blocking=True)
    if config["channels_last"]:
        images = images.to(memory_format=torch.channels_last)
    with torch.autocast(device_type=device.split(":")[0], dtype=config["amp_dtype"], enabled=device == "cuda"):
        if config["expert_thresholds"] is None:
            mask_logits, cls_logits = model(images)
            routes = None
        else:
            mask_logits, cls_logits, router_logits = model(images, return_router=True)
            routes = router_logits.argmax(1).cpu().numpy()
    return (torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0],
            torch.sigmoid(cls_logits.float().flatten()).cpu().numpy(), routes)


def native_mask(probability: np.ndarray, shape: tuple[int, int], cls_probability: float,
                config: dict, route: int | None = None) -> np.ndarray:
    """Resize probabilities before applying the frozen policy; return native L/0–255."""
    h, w = shape
    probability = cv2.resize(probability, (w, h), interpolation=cv2.INTER_LINEAR)
    threshold = config["threshold"] if config["expert_thresholds"] is None else config["expert_thresholds"][int(route)]
    mask = probability >= threshold
    if cls_probability < config["cls_threshold"] or mask.mean() < config["min_area"]:
        mask = np.zeros_like(mask)
    return mask.astype(np.uint8) * 255


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, config = load_inference(ckpt, device, args.use_ema, threshold=args.threshold,
                                  cls_threshold=args.cls_threshold, min_area=args.min_area)
    print(f"пороги: маска={config['expert_thresholds'] or config['threshold']} "
          f"cls={config['cls_threshold']} min_area={config['min_area']}", flush=True)

    with open(args.test_csv, newline="", encoding="utf-8") as f:
        rows = [r["img_path"].strip() for r in csv.DictReader(f)]
    if (not rows or any(not row for row in rows) or len(set(rows)) != len(rows)
            or len({Path(row).stem for row in rows}) != len(rows)):
        raise ValueError("test.csv requires nonempty unique img_path and distinct filename stems")
    print(f"тестовых изображений: {len(rows)}", flush=True)

    source = make_source(args.data)
    ds = TestDataset([args.path_prefix + r for r in rows], source, size=config["size"])
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    out_dir = Path(args.out)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    sub_rows = []
    idx = 0
    for batch in tqdm(loader, desc="predict"):
        probs, cls_probs, routes = infer_batch(model, batch["image"], config, device)
        for i in range(probs.shape[0]):
            h, w = int(batch["orig_h"][i]), int(batch["orig_w"][i])
            mask = native_mask(probs[i], (h, w), cls_probs[i], config, None if routes is None else routes[i])

            rel = rows[idx]
            name = Path(rel).stem + "_pred.png"
            Image.fromarray(mask).save(pred_dir / name, optimize=True)
            sub_rows.append({"img_path": rel, "prediction_path": f"predictions/{name}"})
            idx += 1

    sub_csv = out_dir / "submission.csv"
    with open(sub_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["img_path", "prediction_path"])
        writer.writeheader()
        writer.writerows(sub_rows)
    print(f"{sub_csv}: {len(sub_rows)} строк", flush=True)

    empty = sum(1 for r in sub_rows
                if np.asarray(Image.open(pred_dir / Path(r["prediction_path"]).name)).max() == 0)
    print(f"полностью пустых масок: {empty} ({empty/len(sub_rows)*100:.1f}%)", flush=True)

    if args.zip:
        zip_path = Path(str(out_dir) + ".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(sub_csv, "submission.csv")
            for r in sub_rows:
                z.write(pred_dir / Path(r["prediction_path"]).name, r["prediction_path"])
        print(f"{zip_path}: {zip_path.stat().st_size/2**20:.1f} МБ", flush=True)


if __name__ == "__main__":
    main()
