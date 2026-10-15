"""Инференс на тесте и сборка submission.zip.

Пороги берутся из ``best.json``, посчитанного на валидации: бинаризация маски,
порог классификационной головы и подавление по минимальной площади. Маска
возвращается в исходное разрешение изображения — этого требует формат сабмита.
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm as _tqdm

from .data import TestDataset
from .engine import expert_mask_thresholds, suppressed_by_gates
from .model import build_model, mean_experts_enabled
from .roi import infer_native_roi, infer_native_roi_pair, load_roi_coarse, roi_enabled, validate_roi_bundle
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


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved = ckpt["args"]
    keep_small_masks = saved.get("keep_small_masks", False)
    if type(keep_small_masks) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    best = ckpt.get("best", {})
    mean_experts = mean_experts_enabled(saved, best)
    roi_coarse = validate_roi_bundle(ckpt)
    use_roi = roi_enabled(saved)
    if use_roi and args.batch_size != 1:
        raise ValueError("Frozen native ROI inference requires --batch-size 1")
    expert_thresholds = expert_mask_thresholds(best, saved.get("num_experts", 1), args.threshold)

    # Пороги по умолчанию — подобранные на валидации
    threshold = args.threshold if args.threshold is not None else best.get("threshold", 0.5)
    cls_threshold = (args.cls_threshold if args.cls_threshold is not None
                     else best.get("cls_threshold", 0.0))
    min_area = args.min_area if args.min_area is not None else best.get("min_area", 0.0)
    print(f"пороги: маска={expert_thresholds or threshold} cls={cls_threshold} min_area={min_area}", flush=True)

    model = build_model(
        encoder=saved["encoder"], decoder=saved["decoder"],
        encoder_weights=None, use_forensic_stem=not saved["no_forensic_stem"],
        num_experts=saved.get("num_experts", 1),
        encoder_normalization=saved.get("encoder_normalization", False),
        forensic_fusion=saved.get("forensic_fusion", False),
        decoder_channels=tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
        img_size=saved["size"] if saved.get("forensic_fusion", False) else None,
        **({"mean_experts": True} if mean_experts else {}),
    )
    state = ckpt["ema"] if (args.use_ema and ckpt.get("ema")) else ckpt["model"]
    model.load_state_dict(state)
    model = model.to(device).eval()
    channels_last = saved.get("channels_last", False)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    amp_dtype = torch.bfloat16 if ckpt.get("amp_dtype") == "bfloat16" else torch.float16
    coarse_model = load_roi_coarse(roi_coarse, device) if roi_coarse is not None else None

    with open(args.test_csv, newline="", encoding="utf-8") as f:
        rows = [r["img_path"].strip() for r in csv.DictReader(f)]
    if (not rows or any(not row for row in rows) or len(set(rows)) != len(rows)
            or len({Path(row).stem for row in rows}) != len(rows)):
        raise ValueError("test.csv requires nonempty unique img_path and distinct filename stems")
    print(f"тестовых изображений: {len(rows)}", flush=True)

    source = make_source(args.data)
    if use_roi:
        loader = rows
    else:
        ds = TestDataset([args.path_prefix + r for r in rows], source, size=saved["size"])
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    out_dir = Path(args.out)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    sub_rows = []
    idx = 0
    for batch in tqdm(loader, desc="predict"):
        if use_roi:
            original = np.asarray(Image.open(io.BytesIO(source.read(args.path_prefix + batch))).convert("RGB"))
            probability, cls_probability = (infer_native_roi_pair(coarse_model, model, original, device, amp_dtype, channels_last)
                if coarse_model is not None else infer_native_roi(model, original, device, amp_dtype, channels_last))
            probs, cls_probs = probability[None], [cls_probability]
        else:
            images = batch["image"].to(device, non_blocking=True)
            if channels_last:
                images = images.to(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype,
                                enabled=device == "cuda"):
                if expert_thresholds is None:
                    mask_logits, cls_logits = model(images)
                else:
                    mask_logits, cls_logits, router_logits = model(images, return_router=True)
            probs = torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0]
            cls_probs = torch.sigmoid(cls_logits.float().flatten()).cpu().numpy()
            if expert_thresholds is not None:
                routes = router_logits.argmax(1).cpu().numpy()

        for i in range(probs.shape[0]):
            h, w = probs[i].shape if use_roi else (int(batch["orig_h"][i]), int(batch["orig_w"][i]))
            # Растягиваем вероятности и только потом бинаризуем: пороговать в
            # рабочем разрешении и увеличивать готовую маску — значит получить
            # ступенчатую границу и потерять доли Dice
            prob_full = probs[i] if use_roi else cv2.resize(probs[i], (w, h), interpolation=cv2.INTER_LINEAR)
            mask_threshold = threshold if expert_thresholds is None else expert_thresholds[int(routes[i])]
            m = prob_full >= mask_threshold
            # Кадр признан чистым либо пятно слишком мало — отдаём пустую маску
            if suppressed_by_gates(cls_probs[i], m.mean(), cls_threshold, min_area, keep_small_masks):
                m = np.zeros_like(m)
            mask = m.astype(np.uint8) * 255

            rel = rows[idx]
            name = Path(rel).stem + "_pred.png"
            Image.fromarray(mask).save(pred_dir / name, compress_level=1)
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
