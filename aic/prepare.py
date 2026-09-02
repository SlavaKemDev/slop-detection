"""Детерминированная подготовка официального stage1 для обучения.

Все train-изображения приводятся к одному размеру и JPEG-профилю, маски
бинаризуются, а совместимый ``stage1/train.csv`` сохраняется рядом с ними.
Исходные файлы не изменяются; прерванный запуск можно повторить.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-data", required=True,
                        help="каталог после распаковки train_stage1.zip")
    parser.add_argument("--out", required=True, help="каталог подготовленных данных")
    parser.add_argument("--size", type=int, default=576)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _find_train_csv(root: Path) -> Path:
    for candidate in (root / "stage1/train.csv", root / "train.csv"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"не найден stage1/train.csv внутри {root}")


def _resolve_path(raw_root: Path, csv_dir: Path, value: object) -> tuple[Path, Path] | None:
    """Вернуть исходный путь и путь относительно корня распакованных данных."""
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip().replace("\\", "/")
    for candidate in (raw_root / value, csv_dir / value):
        if candidate.is_file():
            source = candidate.resolve()
            try:
                return source, source.relative_to(raw_root)
            except ValueError as exc:
                raise ValueError(f"путь из CSV выходит за --raw-data: {value}") from exc
    raise FileNotFoundError(f"файл из train.csv не найден: {value}")


def _save_image(source: Path, destination: Path, size: int, overwrite: bool) -> None:
    if destination.is_file() and not overwrite:
        return
    with Image.open(source) as image:
        array = np.asarray(image.convert("RGB"))
    array = cv2.resize(array, (size, size), interpolation=cv2.INTER_LINEAR)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    image = Image.fromarray(array)
    if destination.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(temporary, format="JPEG", quality=100, subsampling=0)
    else:
        image.save(temporary, format="PNG")
    temporary.replace(destination)


def _save_mask(source: Path, destination: Path, size: int, overwrite: bool) -> float:
    if destination.is_file() and not overwrite:
        with Image.open(destination) as image:
            return float((np.asarray(image) > 128).mean())
    with Image.open(source) as image:
        mask = np.asarray(image)
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 128).astype(np.uint8)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    Image.fromarray(mask * 255).save(temporary, format="PNG")
    temporary.replace(destination)
    return float(mask.mean())


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_data).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve()
    if raw_root == out_root:
        raise ValueError("--out должен отличаться от --raw-data")
    train_csv = _find_train_csv(raw_root)
    table = pd.read_csv(train_csv, low_memory=False).reset_index(drop=True)
    required = ("orgl_img_path", "chng_img_path", "gt_path")
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f"в {train_csv} отсутствуют колонки: {sorted(missing)}")

    resolved = {
        column: [_resolve_path(raw_root, train_csv.parent, value) for value in table[column]]
        for column in required
    }
    image_jobs: dict[Path, Path] = {}
    mask_jobs: dict[Path, Path] = {}
    for column in ("orgl_img_path", "chng_img_path"):
        for pair in resolved[column]:
            if pair is not None:
                source, relative = pair
                image_jobs[out_root / relative] = source
    for pair in resolved["gt_path"]:
        if pair is not None:
            source, relative = pair
            mask_jobs[out_root / relative] = source

    def prepare_image(item: tuple[Path, Path]) -> None:
        destination, source = item
        _save_image(source, destination, args.size, args.overwrite)

    print(f"изображений: {len(image_jobs)}, масок: {len(mask_jobs)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(tqdm(pool.map(prepare_image, image_jobs.items()),
                  total=len(image_jobs), desc="images"))

    def prepare_mask(item: tuple[Path, Path]) -> tuple[Path, float]:
        destination, source = item
        return destination, _save_mask(source, destination, args.size, args.overwrite)

    mask_areas: dict[Path, float] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for destination, area in tqdm(pool.map(prepare_mask, mask_jobs.items()),
                                      total=len(mask_jobs), desc="masks"):
            mask_areas[destination] = area

    enriched = table.copy()
    for column in required:
        enriched[column] = [pair[1].as_posix() if pair is not None else None
                            for pair in resolved[column]]
    enriched["area_frac"] = [
        mask_areas[out_root / pair[1]] if pair is not None else 0.0
        for pair in resolved["gt_path"]
    ]
    enriched["is_neg"] = enriched["area_frac"] == 0.0
    if "source" not in enriched:
        enriched["source"] = "stage1"

    output_csv = out_root / "stage1/train.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_csv, index=False)
    manifest = {
        "raw_data": str(raw_root), "size": args.size, "jpeg_quality": 100,
        "jpeg_subsampling": 0, "image_interpolation": "cv2.INTER_LINEAR",
        "mask_interpolation": "cv2.INTER_NEAREST", "rows": len(enriched),
        "positive": int((~enriched["is_neg"]).sum()),
        "negative": int(enriched["is_neg"].sum()),
    }
    (out_root / "preprocess.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"индекс: {output_csv}", flush=True)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
