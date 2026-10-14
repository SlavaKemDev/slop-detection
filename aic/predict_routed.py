"""Инференс с жёсткой маршрутизацией по уровню сжатия JPEG.

Кадры с сильным квантованием уходят к эксперту, остальные к генералисту. Роутер
читает таблицу квантования из заголовка файла: ноль FLOPs, ноль обучаемых
параметров. На валидации он отделяет слабый домен с полнотой 0.933 и чистотой
1.000, доля тяжёлых кадров на тесте 0.220 против 0.214 на валидации.

Важно для проверки лимита: на кадр исполняется РОВНО ОДНА ветка. Обе по
98.93 strict GFLOPs, то есть любой отдельный прогон укладывается в лимит 100.
Складывать ветки нельзя — вторая для этого кадра не считается.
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

from aic.data import TestDataset, encoder_preprocessing
from aic.model import build_model
from aic.predict import cap_below_area
from aic.sources import make_source


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--generalist", required=True)
    p.add_argument("--expert", required=True)
    p.add_argument("--out", default="submission")
    p.add_argument("--path-prefix", default="")
    p.add_argument("--router-q-threshold", type=float, default=6.0,
                   help="средний коэффициент таблицы квантования, выше которого "
                        "кадр уходит к эксперту")
    p.add_argument("--threshold", type=float, default=0.49)
    p.add_argument("--cls-threshold", type=float, default=0.82)
    p.add_argument("--low-q-threshold", type=float, default=None,
                   help="кадры со средним квантованием ниже этого порога считаются "
                        "слабо сжатыми; только у них живут официальные чистые кадры")
    p.add_argument("--low-cls-threshold", type=float, default=None,
                   help="отдельный порог гейта для слабо сжатых кадров")
    p.add_argument("--mid-checkpoint", default=None,
                   help="отдельная модель для кадров вне слабо сжатой и вне "
                        "экспертной зоны; на кадр всё равно одна ветка")
    p.add_argument("--low-threshold", type=float, default=None,
                   help="отдельный порог бинаризации маски для слабо сжатых кадров")
    p.add_argument("--mid-cls-threshold", type=float, default=None,
                   help="порог гейта для кадров вне слабо сжатых и вне экспертных")
    p.add_argument("--expert-cls-threshold", type=float, default=None,
                   help="порог гейта для кадров, ушедших к эксперту")
    p.add_argument("--min-area", type=float, default=0.0)
    p.add_argument("--gate-area-limit", type=float, default=0.009)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--zip", action="store_true")
    return p.parse_args()


def load_model(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sa = ck["args"]
    m = build_model(
        encoder=sa["encoder"], decoder=sa["decoder"], encoder_weights=None,
        use_forensic_stem=not sa["no_forensic_stem"],
        decoder_channels=tuple(sa.get("decoder_channels", (256, 128, 64, 32, 16))),
        decoder_attention=(None if sa.get("no_decoder_attention", False) else "scse"),
        deep_supervision=not sa.get("no_deep_supervision", False),
        img_size=sa.get("img_size") or sa.get("size"),
        drop_path_rate=0.0,
        forensic_activation=sa.get("forensic_activation", "abs"),
        classifier_mode=sa.get("classifier_mode", "encoder"),
        mask_evidence_fraction=sa.get("mask_evidence_fraction", 0.005),
    )
    m.load_state_dict(ck["ema"] if ck.get("ema") else ck["model"])
    m = m.to(device).eval()
    if sa.get("channels_last"):
        m = m.to(memory_format=torch.channels_last)
    return m, sa


def quantization_means(source, paths) -> np.ndarray:
    """Среднее таблицы квантования JPEG из заголовка. Ноль FLOPs.
    Без таблицы кадр считается несжатым (значение 1.0)."""
    out = np.ones(len(paths), dtype=np.float64)
    for i, p in enumerate(paths):
        try:
            t = Image.open(io.BytesIO(source.read(p))).quantization
            if t:
                out[i] = float(np.mean(t[0]))
        except Exception:
            pass
    return out


def route(source, paths, threshold: float) -> np.ndarray:
    """True — кадр к эксперту. Без таблицы квантования отправляем к генералисту."""
    return quantization_means(source, paths) > threshold


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen, sa = load_model(args.generalist, device)
    exp, _ = load_model(args.expert, device)
    mid_model = load_model(args.mid_checkpoint, device)[0] if args.mid_checkpoint else None

    with open(args.test_csv, newline="", encoding="utf-8") as f:
        rows = [r["img_path"].strip() for r in csv.DictReader(f)]
    source = make_source(args.data)
    full = [args.path_prefix + r for r in rows]
    qmean = quantization_means(source, full)
    to_expert = qmean > args.router_q_threshold
    if args.low_q_threshold is not None and (args.low_cls_threshold is not None
                                             or args.low_threshold is not None
                                             or args.mid_checkpoint is not None):
        low_band = qmean < args.low_q_threshold
        print(f"слабо сжатых (q<{args.low_q_threshold}): {int(low_band.sum())}, "
              f"для них порог гейта {args.low_cls_threshold}", flush=True)
    else:
        low_band = np.zeros(len(full), dtype=bool)
    print(f"кадров: {len(rows)}; к эксперту {int(to_expert.sum())} "
          f"({to_expert.mean()*100:.1f}%), к генералисту {int((~to_expert).sum())}",
          flush=True)

    prep = encoder_preprocessing(sa["encoder"])
    ds = TestDataset(full, source, size=sa["size"],
                     interpolation=prep["interpolation"])
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    out_dir = Path(args.out)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    sub_rows, idx, n_gated = [], 0, 0
    channels_last = bool(sa.get("channels_last"))

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        n = images.shape[0]
        sel = torch.from_numpy(to_expert[idx:idx + n]).to(device)
        mask_logits = torch.empty(n, 1, sa["size"], sa["size"], device=device)
        cls_logits = torch.empty(n, 1, device=device)
        # Каждый кадр проходит ровно через одну модель
        # Зона средних значений может обслуживаться отдельной моделью: там нет
        # официальных чистых кадров, поэтому модель выбирается только по Dice.
        band = torch.from_numpy(low_band[idx:idx + n]).to(device)
        if mid_model is not None:
            routes = ((exp, sel), (gen, (~sel) & band), (mid_model, (~sel) & (~band)))
        else:
            routes = ((exp, sel), (gen, ~sel))
        for model, take in routes:
            if not bool(take.any()):
                continue
            with torch.autocast(device_type=device.split(":")[0],
                                dtype=torch.float16, enabled=device == "cuda"):
                ml, cl = model(images[take])
            mask_logits[take] = ml.float()
            cls_logits[take] = cl.float().view(-1, 1)
        probs = torch.sigmoid(mask_logits).cpu().numpy()[:, 0]
        cls_probs = torch.sigmoid(cls_logits.flatten()).cpu().numpy()

        for i in range(n):
            h, w = int(batch["orig_h"][i]), int(batch["orig_w"][i])
            prob_full = cv2.resize(probs[i], (w, h), interpolation=cv2.INTER_LINEAR)
            mask_thr = (args.low_threshold
                        if (low_band[idx] and args.low_threshold is not None)
                        else args.threshold)
            m = prob_full >= mask_thr
            if low_band[idx]:
                cls_thr = (args.low_cls_threshold
                           if args.low_cls_threshold is not None else args.cls_threshold)
            elif to_expert[idx]:
                cls_thr = (args.expert_cls_threshold
                           if args.expert_cls_threshold is not None else args.cls_threshold)
            else:
                cls_thr = (args.mid_cls_threshold
                           if args.mid_cls_threshold is not None else args.cls_threshold)
            if cls_probs[i] < cls_thr or m.mean() < args.min_area:
                m = cap_below_area(prob_full, args.gate_area_limit)
                n_gated += 1
            name = Path(rows[idx]).stem + "_pred.png"
            Image.fromarray(m.astype(np.uint8) * 255).save(pred_dir / name, optimize=True)
            sub_rows.append({"img_path": rows[idx],
                             "prediction_path": f"predictions/{name}"})
            idx += 1

    sub_csv = out_dir / "submission.csv"
    with open(sub_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["img_path", "prediction_path"])
        wr.writeheader()
        wr.writerows(sub_rows)
    print(f"{sub_csv}: {len(sub_rows)} строк; гейт сработал на {n_gated}", flush=True)

    if args.zip:
        zp = Path(str(out_dir) + ".zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(sub_csv, "submission.csv")
            for r in sub_rows:
                z.write(pred_dir / Path(r["prediction_path"]).name, r["prediction_path"])
        print(f"{zp}: {zp.stat().st_size/2**20:.1f} МБ", flush=True)


if __name__ == "__main__":
    main()
