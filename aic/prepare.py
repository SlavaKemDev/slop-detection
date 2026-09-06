"""Подготовка индекса официального stage1 без изменения изображений.

Раньше этот шаг ресайзил train в 576x576 и повторно сохранял JPEG. Затем loader
ещё раз ресайзил кадр в 512x512, тогда как test проходил только один resize.
Для forensic-задачи это создаёт заметный train/test shift, поэтому теперь здесь
вычисляются только метаданные, а оригинальные файлы остаются единственным
источником пикселей.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-data", required=True,
                        help="каталог после распаковки train_stage1.zip")
    parser.add_argument("--out", required=True, help="каталог для индекса и manifest")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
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


def _mask_area(source: Path) -> float:
    with Image.open(source) as image:
        mask = np.asarray(image)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return float((mask > 128).mean())


def prepare_index(raw_data: str | Path, out: str | Path, workers: int = 8) -> Path:
    """Построить индекс и вернуть путь к CSV; повторный вызов безопасен."""
    workers = max(1, workers)
    raw_root = Path(raw_data).expanduser().resolve()
    out_root = Path(out).expanduser().resolve()
    if raw_root == out_root:
        raise ValueError("--out должен отличаться от --raw-data")
    output_csv = out_root / "stage1/train.csv"
    manifest_path = out_root / "preprocess.json"
    if output_csv.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("index_version") == 2 and
                Path(manifest.get("raw_data", "")).resolve() == raw_root):
            print(f"индекс уже готов: {output_csv}", flush=True)
            return output_csv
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
    mask_sources = sorted({pair[0] for pair in resolved["gt_path"] if pair is not None})
    print(f"масок для анализа: {len(mask_sources)}", flush=True)
    mask_areas: dict[Path, float] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for source, area in zip(mask_sources,
                                tqdm(pool.map(_mask_area, mask_sources),
                                     total=len(mask_sources), desc="masks")):
            mask_areas[source] = area

    enriched = table.copy()
    for column in required:
        enriched[column] = [pair[1].as_posix() if pair is not None else None
                            for pair in resolved[column]]
    enriched["area_frac"] = [
        mask_areas[pair[0]] if pair is not None else 0.0
        for pair in resolved["gt_path"]
    ]
    enriched["is_neg"] = enriched["area_frac"] == 0.0
    if "source" not in enriched:
        enriched["source"] = "stage1"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_csv, index=False)
    manifest = {
        "index_version": 2,
        "raw_data": str(raw_root), "pixels_materialized": False, "rows": len(enriched),
        "positive": int((~enriched["is_neg"]).sum()),
        "negative": int(enriched["is_neg"].sum()),
    }
    (out_root / "preprocess.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"индекс: {output_csv}", flush=True)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    return output_csv


def main() -> None:
    args = parse_args()
    prepare_index(args.raw_data, args.out, args.workers)


if __name__ == "__main__":
    main()
