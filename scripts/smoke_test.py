"""Локальный end-to-end smoke-тест без конкурсных данных и сети.

Создаёт крошечный синтетический датасет в формате stage1, обучает ResNet18+UNet
два шага на CPU/GPU, запускает инференс и проверяет содержимое submission.zip.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml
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


def _verify_fixed_sample_logging() -> None:
    """Проверить формирование четырёх Comet-картинок без сетевого Comet SDK."""
    project = Path(__file__).resolve().parents[1]
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    from aic.train import _log_fixed_samples

    class Dataset:
        def __getitem__(self, index: int) -> dict:
            image = torch.full((3, 16, 16), 0.25 + index * 0.25)
            mask = torch.zeros(1, 16, 16)
            if index == 0:
                mask[:, 4:12, 4:12] = 1
            return {"image": image, "mask": mask}

    class Model(torch.nn.Module):
        def forward(self, images: torch.Tensor):
            mask = torch.full((len(images), 1, 16, 16), -2.0)
            mask[:, :, 5:11, 5:11] = 2.0
            classification = torch.tensor([[2.0], [-2.0], [2.0], [-2.0]])
            return mask, classification

    class Recorder:
        enabled = True

        def __init__(self):
            self.images: list[dict] = []
            self.metrics: dict[str, float] = {}

        def log_image(self, image_data, **kwargs):
            assert isinstance(image_data, Image.Image)
            assert image_data.size == (48, 58)
            self.images.append(kwargs)

        def log_metrics(self, values, **kwargs):
            del kwargs
            self.metrics.update(values)

    samples = [
        {"split": split, "class": class_name, "name": f"{split}/{class_name}",
         "dataset_index": index, "img_path": f"{split}-{class_name}.jpg",
         "kind": "stage1_pos" if index == 0 else "stage1_neg", "label": 1 - index}
        for split in ("train", "test")
        for index, class_name in enumerate(("positive", "negative"))
    ]
    recorder = Recorder()
    _log_fixed_samples(
        Model(), {"train": Dataset(), "test": Dataset()}, samples, recorder,
        device="cpu", amp_dtype=torch.float16, channels_last=False, epoch=1,
        best={"threshold": 0.5, "cls_threshold": 0.5, "min_area": 0.0},
    )
    assert len(recorder.images) == 4
    assert len(recorder.metrics) == 12


def main() -> None:
    args = parse_args()
    project = Path(__file__).resolve().parents[1]
    context = (nullcontext(Path(args.work_dir).expanduser().resolve())
               if args.work_dir else tempfile.TemporaryDirectory(prefix="aic-smoke-"))
    with context as value:
        root = Path(value)
        root.mkdir(parents=True, exist_ok=True)
        raw_data, test_csv = _make_data(root)
        managed_data = root / "data"
        shutil.copytree(raw_data, managed_data / "raw", dirs_exist_ok=True)
        shutil.copytree(test_csv.parent, managed_data / "raw/test_stage1", dirs_exist_ok=True)
        config = {
            "run_name": "smoke",
            "paths": {
                "data": str(managed_data),
                "checkpoints": str(root / "checkpoints"),
                "logs": str(root / "logs"),
                "submissions": str(root / "submissions"),
            },
            "data": {"prepare_workers": 2},
            "model": {
                "encoder": "resnet18", "encoder_weights": "none",
                "decoder": "unet", "decoder_channels": [128, 64, 32, 16, 8],
                "size": 64, "no_decoder_attention": True,
            },
            "training": {
                "batch_size": 2, "num_workers": 0, "epoch_samples": 4,
                "seed": 42, "ema_decay": 0,
            },
            "loss": {"focal": True, "lovasz_weight": 0.5},
            "stages": [{"name": "base", "epochs": 1, "lr": 1e-3}],
            "comet": {"enabled": False},
            "submission": {
                "enabled": True, "batch_size": 2, "num_workers": 0,
                "path_prefix": "",
            },
        }
        config_path = root / "smoke.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        _run([
            sys.executable, "-m", "aic.launch", "--root", str(project),
            "--config", str(config_path),
        ], project)
        output = root / "submissions/smoke.zip"
        _verify_submission(output, [(75, 61), (69, 83), (92, 70)])
        assert (root / "checkpoints/smoke/base/best.pth").is_file()
        assert (root / "logs/smoke/base/train.log").is_file()
        fixed_samples = json.loads(
            (root / "logs/smoke/base/fixed_samples.json").read_text(encoding="utf-8")
        )
        assert {sample["name"] for sample in fixed_samples} == {
            "train/positive", "train/negative", "test/positive", "test/negative"
        }
        _verify_fixed_sample_logging()
        print(f"SMOKE OK: launcher → train → val → checkpoint → {output}", flush=True)


if __name__ == "__main__":
    main()
