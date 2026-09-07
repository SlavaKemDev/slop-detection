"""One-shot evaluation of the frozen hard top-1 policy on sealed holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .calibrate_moe import _route_counts
from .data import DatasetConfig, ManipulationDataset, encoder_preprocessing
from .engine import aic_from_stats, collect_val_stats, seed_worker, set_seed
from .index import build_index, describe_three_way_split, make_three_way_split
from .moe import EXPERT_SIZE
from .moe_policy import DeploymentPolicy
from .predict_moe import load_model
from .sources import make_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--mask-data", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--deployment-config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.06)
    parser.add_argument("--holdout-ratio", type=float, default=0.06)
    parser.add_argument("--stage1-neg-val-ratio", type=float, default=0.20)
    parser.add_argument("--stage1-neg-holdout-ratio", type=float, default=0.20)
    parser.add_argument("--holdout-generators", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output = Path(args.out).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    index = build_index(args.index, seed=args.seed)
    generators = ([item.strip() for item in args.holdout_generators.split(",") if item.strip()]
                  if args.holdout_generators else None)
    train, calibration, holdout = make_three_way_split(
        index, val_ratio=args.val_ratio, holdout_ratio=args.holdout_ratio,
        seed=args.seed, stage1_neg_val_ratio=args.stage1_neg_val_ratio,
        stage1_neg_holdout_ratio=args.stage1_neg_holdout_ratio,
        holdout_generators=generators,
    )
    print(describe_three_way_split(train, calibration, holdout), flush=True)
    holdout.to_csv(output / "holdout_split.csv", index=False)

    interpolation = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")["interpolation"]
    dataset = ManipulationDataset(
        holdout, make_source(args.data), make_source(args.mask_data),
        DatasetConfig(
            size=EXPERT_SIZE, forensic_size=EXPERT_SIZE, train=False,
            interpolation=interpolation, seed=args.seed,
        ),
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = (torch.bfloat16 if device == "cuda" and
                 torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)
    model = load_model(args.checkpoint, use_ema=args.use_ema).to(device).eval()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    policy = DeploymentPolicy.load(args.deployment_config)
    thresholds = np.asarray([policy.pixel_threshold], dtype=np.float64)
    stats = collect_val_stats(
        model, loader, device, thresholds, amp_dtype,
        kind=holdout["kind"].to_numpy(), channels_last=args.channels_last,
    )
    metrics = aic_from_stats(
        stats, 0, policy.cls_threshold, policy.min_area,
        neg_kinds=("stage1_neg",),
    )
    routes = _route_counts(model, loader, device, amp_dtype, args.channels_last)
    result = {
        **metrics,
        "routes": routes,
        "n_holdout": len(holdout),
        "selection_performed": False,
        "hard_top1": True,
        "experts_executed_per_image": 1,
        "deployment_policy": vars(policy),
    }
    (output / "holdout.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
