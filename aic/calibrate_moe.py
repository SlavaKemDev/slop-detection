"""Calibrate the complete frozen MoE on the calibration split.

Both experts are evaluated counterfactually only while calibrating.  The saved
policy is later evaluated once on untouched holdout with true top-1 routing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import DatasetConfig, ManipulationDataset, encoder_preprocessing
from .engine import collect_val_stats, seed_worker, set_seed
from .index import build_index, describe_three_way_split, make_three_way_split
from .moe import EXPERT_SIZE
from .moe_policy import tune_policy
from .predict_moe import load_components
from .sources import make_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--mask-data", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--router-checkpoint", required=True)
    parser.add_argument("--subtle-checkpoint", required=True)
    parser.add_argument("--obvious-checkpoint", required=True)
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
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


@torch.no_grad()
def _router_probabilities(router, loader, device: str, amp_dtype, channels_last: bool):
    router.eval()
    rows = []
    for batch in tqdm(loader, desc="router-calibration", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        if channels_last:
            image = image.to(memory_format=torch.channels_last)
        with torch.autocast(
            device_type=device.split(":")[0], dtype=amp_dtype,
            enabled=device.startswith("cuda"),
        ):
            logits = router(image)
        rows.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(rows)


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
    calibration.to_csv(output / "calibration_split.csv", index=False)
    holdout[["group"]].drop_duplicates().to_csv(
        output / "sealed_holdout_groups.csv", index=False
    )

    interpolation = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")["interpolation"]
    dataset = ManipulationDataset(
        calibration, make_source(args.data), make_source(args.mask_data),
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
    router, subtle, obvious = load_components(args)
    router, subtle, obvious = router.to(device).eval(), subtle.to(device).eval(), obvious.to(device).eval()
    if args.channels_last:
        router = router.to(memory_format=torch.channels_last)
        subtle = subtle.to(memory_format=torch.channels_last)
        obvious = obvious.to(memory_format=torch.channels_last)

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 3)
    probability = _router_probabilities(
        router, loader, device, amp_dtype, args.channels_last
    )
    subtle_stats = collect_val_stats(
        subtle, loader, device, thresholds, amp_dtype, desc="subtle-counterfactual",
        kind=calibration["kind"].to_numpy(), channels_last=args.channels_last,
    )
    obvious_stats = collect_val_stats(
        obvious, loader, device, thresholds, amp_dtype, desc="obvious-counterfactual",
        kind=calibration["kind"].to_numpy(), channels_last=args.channels_last,
    )
    policy, metrics = tune_policy(probability, subtle_stats, obvious_stats)
    metadata = {
        "selection_split": "calibration",
        "n_calibration": len(calibration),
        "metrics": metrics,
        "router_checkpoint": str(Path(args.router_checkpoint).resolve()),
        "subtle_checkpoint": str(Path(args.subtle_checkpoint).resolve()),
        "obvious_checkpoint": str(Path(args.obvious_checkpoint).resolve()),
    }
    policy.save(output / "deployment.json", metadata=metadata)
    np.save(output / "router_probability.npy", probability)
    print(json.dumps({"policy": vars(policy), **metadata}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
