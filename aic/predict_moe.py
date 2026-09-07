"""Hard-routed MoE v6 inference and submission packaging."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import TestDataset, encoder_preprocessing
from .moe import (
    EXPERT_DECODER_CHANNELS,
    EXPERT_SIZE,
    ROUTER_SIZE,
    ROUTE_NAMES,
    HardRoutedMoE,
    ImageRouter,
    build_expert,
    checkpoint_state,
)
from .sources import make_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--router-checkpoint", required=True)
    parser.add_argument("--subtle-checkpoint", required=True)
    parser.add_argument("--obvious-checkpoint", required=True)
    parser.add_argument("--out", default="submission-moe-v6")
    parser.add_argument("--path-prefix", default="test_stage1/")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--fake-threshold", type=float, default=0.5)
    parser.add_argument("--obvious-threshold", type=float, default=0.5)
    parser.add_argument("--min-area", type=float, default=0.0)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zip", action="store_true")
    return parser.parse_args()


def _load(path: str) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"{path} is not a checkpoint dictionary")
    return checkpoint


def _state(checkpoint: dict, use_ema: bool):
    if use_ema and isinstance(checkpoint.get("ema"), dict):
        return checkpoint["ema"]
    if isinstance(checkpoint.get("model"), dict):
        return checkpoint["model"]
    return checkpoint_state(checkpoint)


def _validate_expert(checkpoint: dict, role: str) -> None:
    if checkpoint.get("architecture_version") != 6:
        raise ValueError(f"{role} expert must have architecture_version=6")
    if checkpoint.get("component") != "expert" or checkpoint.get("expert_role") != role:
        raise ValueError(f"expected {role} expert checkpoint")
    saved = checkpoint.get("args", {})
    expected = {
        "architecture": "combined",
        "encoder": "tu-maxvit_tiny_tf_512.in1k",
        "decoder": "unet",
        "no_forensic_stem": False,
        "forensic_activation": "abs",
        "no_decoder_attention": True,
        "no_deep_supervision": False,
    }
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f"{role} expert {key}={saved.get(key)!r}, expected {value!r}")
    if int(saved.get("size", -1)) != EXPERT_SIZE:
        raise ValueError(f"{role} expert size must be {EXPERT_SIZE}")
    if tuple(saved.get("decoder_channels", ())) != EXPERT_DECODER_CHANNELS:
        raise ValueError(f"{role} expert decoder channels violate v6 contract")
    if saved.get("image_classifier", True):
        raise ValueError(f"{role} expert must not contain an image classifier")
    if int(saved.get("forensic_size") or -1) != EXPERT_SIZE:
        raise ValueError(f"{role} expert requires the 576 forensic view")


def build_from_checkpoints(args: argparse.Namespace) -> HardRoutedMoE:
    router_checkpoint = _load(args.router_checkpoint)
    subtle_checkpoint = _load(args.subtle_checkpoint)
    obvious_checkpoint = _load(args.obvious_checkpoint)
    if (router_checkpoint.get("architecture_version") != 6 or
            router_checkpoint.get("component") != "router"):
        raise ValueError("invalid MoE v6 router checkpoint")
    router_args = router_checkpoint.get("args", {})
    if (int(router_args.get("router_size", -1)) != ROUTER_SIZE or
            int(router_args.get("image_size", -1)) != EXPERT_SIZE):
        raise ValueError("router checkpoint violates the fixed 576 -> 352 contract")
    _validate_expert(subtle_checkpoint, "subtle")
    _validate_expert(obvious_checkpoint, "obvious")

    router = ImageRouter(input_size=ROUTER_SIZE)
    subtle = build_expert(encoder_weights=None, deep_supervision=True)
    obvious = build_expert(encoder_weights=None, deep_supervision=True)
    router.load_state_dict(_state(router_checkpoint, args.use_ema))
    subtle.load_state_dict(_state(subtle_checkpoint, args.use_ema))
    obvious.load_state_dict(_state(obvious_checkpoint, args.use_ema))
    subtle_mask_threshold = float(subtle_checkpoint.get("best", {}).get(
        "expert_route_threshold", subtle_checkpoint.get("best", {}).get("threshold", 0.5)
    ))
    obvious_mask_threshold = float(obvious_checkpoint.get("best", {}).get(
        "expert_route_threshold", obvious_checkpoint.get("best", {}).get("threshold", 0.5)
    ))
    return HardRoutedMoE(
        router, subtle, obvious,
        fake_threshold=args.fake_threshold,
        obvious_threshold=args.obvious_threshold,
        subtle_mask_threshold=subtle_mask_threshold,
        obvious_mask_threshold=obvious_mask_threshold,
    )


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_from_checkpoints(args).to(device).eval()
    model = model.to(memory_format=torch.channels_last)

    with open(args.test_csv, newline="", encoding="utf-8") as stream:
        rows = [row["img_path"].strip() for row in csv.DictReader(stream)]
    source = make_source(args.data)
    interpolation = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")["interpolation"]
    dataset = TestDataset(
        [args.path_prefix + row for row in rows], source,
        size=EXPERT_SIZE, forensic_size=EXPERT_SIZE,
        interpolation=interpolation,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    output = Path(args.out)
    prediction_dir = output / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    submission_rows: list[dict[str, str]] = []
    route_counts: Counter[str] = Counter()
    row_index = 0
    for batch in tqdm(loader, desc="predict-moe"):
        image = batch["image"].to(
            device, non_blocking=True, memory_format=torch.channels_last
        )
        forensic = batch["forensic_image"].to(
            device, non_blocking=True, memory_format=torch.channels_last
        )
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            mask_logits, _, routes = model(
                image, forensic_image=forensic, return_route=True
            )
        probabilities = torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0]
        routes = routes.cpu().tolist()
        for local_index, (probability, route) in enumerate(zip(probabilities, routes)):
            height, width = int(batch["orig_h"][local_index]), \
                int(batch["orig_w"][local_index])
            full_probability = cv2.resize(
                probability, (width, height), interpolation=cv2.INTER_LINEAR
            )
            mask = full_probability >= args.threshold
            if mask.mean() < args.min_area:
                mask = np.zeros_like(mask)
            relative = rows[row_index]
            name = Path(relative).stem + "_pred.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(
                prediction_dir / name, optimize=True
            )
            submission_rows.append({
                "img_path": relative,
                "prediction_path": f"predictions/{name}",
            })
            route_counts[ROUTE_NAMES[route]] += 1
            row_index += 1

    submission_csv = output / "submission.csv"
    with submission_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("img_path", "prediction_path"))
        writer.writeheader()
        writer.writerows(submission_rows)
    report = {"images": len(rows), "routes": dict(route_counts),
              "threshold": args.threshold, "fake_threshold": args.fake_threshold,
              "obvious_threshold": args.obvious_threshold, "min_area": args.min_area}
    (output / "routing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)

    if args.zip:
        zip_path = Path(str(output) + ".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(submission_csv, "submission.csv")
            for row in submission_rows:
                archive.write(output / row["prediction_path"], row["prediction_path"])
        print(f"{zip_path}: {zip_path.stat().st_size / 2**20:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
