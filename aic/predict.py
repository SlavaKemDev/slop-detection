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

from .data import TestDataset, encoder_preprocessing
from .engine import forward_batch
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
    p.add_argument("--gate-mode", choices=("zero", "cap"), default="zero",
                   help="что делать со сработавшим гейтом: обнулять маску (zero) "
                        "или оставлять её площадью меньше 1% кадра (cap)")
    p.add_argument("--gate-area-limit", type=float, default=0.009,
                   help="потолок площади для --gate-mode cap")
    p.add_argument("--zip", action="store_true", help="упаковать результат в submission.zip")
    return p.parse_args()


def cap_below_area(prob: np.ndarray, limit_frac: float = 0.009,
                   min_threshold: float = 0.05) -> np.ndarray:
    """Самая крупная маска, чья площадь строго меньше ``limit_frac`` кадра.

    Метрика засчитывает ложную тревогу только при ``area >= 0.01``, поэтому на
    чистом кадре такая маска безопасна ровно так же, как пустая. А на правке,
    которую классификационная голова ошибочно отвергла, она даёт ненулевой Dice
    вместо гарантированного нуля. Замена обнуления на это правило не может ни
    увеличить FPR, ни уменьшить Dice.

    Лимит по умолчанию 0.9%, а не 1%: упираясь ровно в порог, маска отстоит от
    него на пару пикселей, и любое округление площади в скорере превратило бы её
    в ложную тревогу. Запас стоит 0.0001 AIC на валидации.
    """
    h, w = prob.shape
    limit = int(limit_frac * h * w)
    if limit <= 2:
        return np.zeros((h, w), dtype=bool)
    k = limit - 1
    tau = float(np.partition(prob.ravel(), -k)[-k])
    # Строгое сравнение снимает вопрос совпадающих вероятностей
    tau = max(tau, float(min_threshold))
    return prob > tau


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("architecture_version") not in (3, 5):
        raise ValueError(
            "checkpoint относится к старой архитектуре; для текущего pipeline "
            "нужен combined checkpoint с architecture_version=3 или 5"
        )
    saved = ckpt["args"]
    if ckpt.get("architecture_version") == 5 and not saved.get("forensic_size"):
        raise ValueError("v5 checkpoint requires its forensic_size preprocessing contract")
    best = ckpt.get("best", {})

    # Пороги по умолчанию — подобранные на валидации
    threshold = args.threshold if args.threshold is not None else best.get("threshold", 0.5)
    cls_threshold = (args.cls_threshold if args.cls_threshold is not None
                     else best.get("cls_threshold", 0.0))
    min_area = args.min_area if args.min_area is not None else best.get("min_area", 0.0)
    print(f"пороги: маска={threshold} cls={cls_threshold} min_area={min_area}", flush=True)

    model = build_model(
        encoder=saved["encoder"], decoder=saved["decoder"],
        encoder_weights=None, use_forensic_stem=not saved["no_forensic_stem"],
        decoder_channels=tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
        decoder_attention=(None if saved.get("no_decoder_attention", False) else "scse"),
        deep_supervision=not saved.get("no_deep_supervision", False),
        img_size=saved.get("img_size") or saved.get("size"),
        drop_path_rate=saved.get("drop_path", 0.0),
        forensic_activation=saved.get("forensic_activation", "abs"),
        classifier_mode=saved.get("classifier_mode", "encoder"),
        mask_evidence_fraction=saved.get("mask_evidence_fraction", 0.005),
        forensic_input_size=saved.get("forensic_size"),
        input_unshuffle=saved.get("input_unshuffle", 1),
    )
    state = ckpt["ema"] if (args.use_ema and ckpt.get("ema")) else ckpt["model"]
    model.load_state_dict(state)
    model = model.to(device).eval()
    channels_last = bool(saved.get("channels_last", False))
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    with open(args.test_csv, newline="", encoding="utf-8") as f:
        rows = [r["img_path"].strip() for r in csv.DictReader(f)]
    print(f"тестовых изображений: {len(rows)}", flush=True)

    source = make_source(args.data)
    preprocessing = encoder_preprocessing(saved["encoder"])
    ds = TestDataset(
        [args.path_prefix + r for r in rows], source,
        size=saved["size"] * saved.get("input_unshuffle", 1),
        interpolation=preprocessing["interpolation"],
        forensic_size=saved.get("forensic_size"),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    out_dir = Path(args.out)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    sub_rows = []
    idx = 0
    for batch in tqdm(loader, desc="predict"):
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16,
                            enabled=device == "cuda"):
            mask_logits, cls_logits = forward_batch(model, batch, device, channels_last)
        probs = torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0]
        cls_probs = torch.sigmoid(cls_logits.float().flatten()).cpu().numpy()

        for i in range(probs.shape[0]):
            h, w = int(batch["orig_h"][i]), int(batch["orig_w"][i])
            # Растягиваем вероятности и только потом бинаризуем: пороговать в
            # рабочем разрешении и увеличивать готовую маску — значит получить
            # ступенчатую границу и потерять доли Dice
            prob_full = cv2.resize(probs[i], (w, h), interpolation=cv2.INTER_LINEAR)
            m = prob_full >= threshold
            # Кадр признан чистым либо пятно слишком мало — отдаём пустую маску
            if cls_probs[i] < cls_threshold or m.mean() < min_area:
                m = (cap_below_area(prob_full, args.gate_area_limit)
                     if args.gate_mode == "cap" else np.zeros_like(m))
            mask = m.astype(np.uint8) * 255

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
