"""Локальный end-to-end smoke-тест без конкурсных данных и сети.

Создаёт крошечный синтетический датасет в формате stage1, обучает ResNet18+UNet
два шага на CPU/GPU, запускает инференс и проверяет содержимое submission.zip.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default=None,
                        help="сохранить артефакты здесь; по умолчанию временный каталог")
    return parser.parse_args()


def _save_jpeg(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, "JPEG", quality=100, subsampling=0)


def _make_data(root: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(42)
    data = root / "raw"
    rows: list[dict[str, object]] = []
    height, width = 72, 80

    for index in range(10):
        key = f"h{index:02d}_scene_{index:02d}"
        src_rel = Path(f"stage1/train/src/{key}.jpg")
        img_rel = Path(f"stage1/train/img/{key}_small.jpg")
        mask_rel = Path(f"stage1/train/mask/{key}.png")
        source = rng.integers(20, 220, size=(height, width, 3), dtype=np.uint8)
        changed = source.copy()
        mask = np.zeros((height, width), dtype=np.uint8)
        is_negative = index >= 6
        if not is_negative:
            top = 8 + index
            left = 10 + 2 * index
            mask[top:top + 24, left:left + 28] = 255
            changed[mask > 0] = np.array([245, 35 + index * 5, 40], dtype=np.uint8)

        _save_jpeg(data / src_rel, source)
        _save_jpeg(data / img_rel, changed)
        (data / mask_rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(data / mask_rel)
        rows.append({
            "orgl_img_path": src_rel.as_posix(),
            "chng_img_path": img_rel.as_posix(),
            "gt_path": mask_rel.as_posix(),
        })

    train_csv = data / "stage1/train.csv"
    train_csv.parent.mkdir(parents=True, exist_ok=True)
    with train_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    test = root / "test"
    test_rows = []
    for index, shape in enumerate(((61, 75), (83, 69), (70, 92))):
        image = rng.integers(20, 220, size=(*shape, 3), dtype=np.uint8)
        rel = Path(f"img/test_{index:02d}.jpg")
        _save_jpeg(test / rel, image)
        test_rows.append({"img_path": rel.as_posix()})
    test_csv = test / "test.csv"
    with test_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["img_path"])
        writer.writeheader()
        writer.writerows(test_rows)
    return data, test_csv


def _run(command: list[str], cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = "42"
    subprocess.run(command, cwd=cwd, env=environment, check=True)


def _verify_submission(path: Path, expected_sizes: list[tuple[int, int]]) -> None:
    if not path.is_file():
        raise AssertionError(f"submission не создан: {path}")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if "submission.csv" not in names:
            raise AssertionError("в ZIP нет submission.csv")
        with archive.open("submission.csv") as raw:
            rows = list(csv.DictReader(line.decode("utf-8") for line in raw))
        if len(rows) != len(expected_sizes):
            raise AssertionError(f"масок {len(rows)}, ожидалось {len(expected_sizes)}")
        for row, expected in zip(rows, expected_sizes):
            prediction = row["prediction_path"]
            if prediction not in names:
                raise AssertionError(f"в ZIP нет {prediction}")
            with archive.open(prediction) as raw:
                with Image.open(raw) as mask:
                    values = set(np.unique(np.asarray(mask)).tolist())
                    if mask.size != expected:
                        raise AssertionError(f"{prediction}: размер {mask.size}, ожидался {expected}")
                    if not values <= {0, 255}:
                        raise AssertionError(f"{prediction}: значения маски {values}")


def main() -> None:
    args = parse_args()
    project = Path(__file__).resolve().parents[1]
    context = (nullcontext(Path(args.work_dir).expanduser().resolve())
               if args.work_dir else tempfile.TemporaryDirectory(prefix="aic-smoke-"))
    with context as value:
        root = Path(value)
        root.mkdir(parents=True, exist_ok=True)
        raw_data, test_csv = _make_data(root)
        data = root / "prepared"
        _run([
            sys.executable, "-m", "aic.prepare",
            "--raw-data", str(raw_data), "--out", str(data),
            "--size", "96", "--workers", "2",
        ], project)
        train_csv = data / "stage1/train.csv"
        if not train_csv.is_file():
            raise AssertionError(f"подготовленный train.csv не создан: {train_csv}")
        run = root / "run"
        _run([
            sys.executable, "-m", "aic.train",
            "--data", str(data), "--index", str(train_csv), "--out", str(run),
            "--encoder", "resnet18", "--encoder-weights", "none",
            "--decoder", "unet", "--size", "64", "--epochs", "1",
            "--batch-size", "2", "--lr", "1e-3", "--num-workers", "0",
            "--epoch-samples", "4", "--ema-decay", "0", "--preprocessed",
        ], project)
        checkpoint = run / "best.pth"
        if not checkpoint.is_file():
            raise AssertionError(f"checkpoint не создан: {checkpoint}")

        output = root / "submission"
        _run([
            sys.executable, "-m", "aic.predict",
            "--data", str(test_csv.parent), "--test-csv", str(test_csv),
            "--checkpoint", str(checkpoint), "--out", str(output),
            "--path-prefix", "", "--batch-size", "2", "--num-workers", "0", "--zip",
        ], project)
        _verify_submission(Path(str(output) + ".zip"), [(75, 61), (69, 83), (92, 70)])
        print(f"SMOKE OK: train → val → checkpoint → predict → {output}.zip", flush=True)


if __name__ == "__main__":
    main()
