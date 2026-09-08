"""True top-1 MoE v6 inference and submission packaging."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import TestDataset, encoder_preprocessing
from .moe import (EXPERT_DECODER_CHANNELS, EXPERT_NAMES, EXPERT_SIZE,
                  MOE_ARCHITECTURE_VERSION, MOE_OBJECTIVE_VERSION, NUM_EXPERTS,
                  ROUTER_SIZE, SoftToHardMoE, build_moe, checkpoint_state)
from .moe_policy import DeploymentPolicy, postprocess_probability
from .sources import make_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--deployment-config", required=True)
    parser.add_argument("--out", default="submission-moe-v6")
    parser.add_argument("--path-prefix", default="test_stage1/")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--zip", action="store_true")
    return parser.parse_args()


def load_model(checkpoint_path: str, *, use_ema: bool = False) -> SoftToHardMoE:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("MoE checkpoint must be a dictionary")
    if (checkpoint.get("architecture_version") != MOE_ARCHITECTURE_VERSION or
            checkpoint.get("objective_version") != MOE_OBJECTIVE_VERSION or
            checkpoint.get("component") != "soft_to_hard_moe" or
            checkpoint.get("num_experts") != NUM_EXPERTS):
        raise ValueError("incompatible soft-to-hard MoE checkpoint")
    saved = checkpoint.get("args", {})
    expected = {
        "num_experts": NUM_EXPERTS,
        "size": EXPERT_SIZE,
        "forensic_size": EXPERT_SIZE,
        "router_size": ROUTER_SIZE,
    }
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f"checkpoint {key}={saved.get(key)!r}, expected {value!r}")
    # The fixed factory is also the FLOPs contract. A changed decoder must not
    # be silently accepted through a checkpoint.
    if tuple(saved.get("decoder_channels", EXPERT_DECODER_CHANNELS)) != EXPERT_DECODER_CHANNELS:
        raise ValueError("checkpoint expert decoder violates the v6 FLOPs contract")
    model = build_moe(encoder_weights=None, deep_supervision=True)
    model.load_state_dict(checkpoint_state(checkpoint, use_ema=use_ema))
    model.set_active_experts(saved.get("active_experts"))
    return model


@torch.no_grad()
def main() -> None:
    args = parse_args()
    policy = DeploymentPolicy.load(args.deployment_config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, use_ema=args.use_ema).to(device).eval()
    model = model.to(memory_format=torch.channels_last)

    with open(args.test_csv, newline="", encoding="utf-8") as stream:
        rows = [row["img_path"].strip() for row in csv.DictReader(stream)]
    interpolation = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")["interpolation"]
    dataset = TestDataset(
        [args.path_prefix + row for row in rows], make_source(args.data),
        size=EXPERT_SIZE, forensic_size=EXPERT_SIZE, interpolation=interpolation,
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
            mask_logits, cls_logits, routes = model(
                image, forensic_image=forensic, return_route=True
            )
        probabilities = torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0]
        classifications = torch.sigmoid(cls_logits.float()).flatten().cpu().numpy()
        routes = routes.cpu().tolist()
        for local_index, (probability, classification, route) in enumerate(zip(
                probabilities, classifications, routes)):
            height = int(batch["orig_h"][local_index])
            width = int(batch["orig_w"][local_index])
            mask = postprocess_probability(
                probability, float(classification), height, width, policy
            )
            relative = rows[row_index]
            name = Path(relative).stem + "_pred.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(
                prediction_dir / name, optimize=True
            )
            submission_rows.append({
                "img_path": relative,
                "prediction_path": f"predictions/{name}",
            })
            route_counts[EXPERT_NAMES[route]] += 1
            row_index += 1

    submission_csv = output / "submission.csv"
    with submission_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("img_path", "prediction_path"))
        writer.writeheader()
        writer.writerows(submission_rows)
    report = {
        "images": len(rows), "routes": dict(route_counts),
        "deployment_policy": vars(policy), "experts_executed_per_image": 1,
    }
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
