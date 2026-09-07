"""Evaluate the deployed hard-routed path on the official grouped validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import DatasetConfig, ManipulationDataset, encoder_preprocessing
from .engine import collect_val_stats, seed_worker, set_seed, tune_thresholds
from .index import build_index, describe_split, split_by_generator, split_index
from .moe import EXPERT_SIZE
from .predict_moe import build_from_checkpoints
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
    parser.add_argument("--fake-threshold", type=float, default=0.5)
    parser.add_argument("--obvious-threshold", type=float, default=0.5)
    parser.add_argument("--val-ratio", type=float, default=0.06)
    parser.add_argument("--holdout-generators", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output = Path(args.out).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    index = build_index(args.index, seed=args.seed)
    if args.holdout_generators:
        generators = [item.strip() for item in args.holdout_generators.split(",") if item.strip()]
        train_index, val_index = split_by_generator(index, generators, args.val_ratio, args.seed)
    else:
        train_index, val_index = split_index(index, args.val_ratio, args.seed)
    print(describe_split(train_index, val_index), flush=True)

    interpolation = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")["interpolation"]
    dataset = ManipulationDataset(
        val_index, make_source(args.data), make_source(args.mask_data),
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
    model = build_from_checkpoints(args).to(device).eval()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    amp_dtype = (torch.bfloat16 if device == "cuda" and
                 torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 3)
    stats = collect_val_stats(
        model, loader, device, thresholds, amp_dtype,
        desc="moe-val", kind=val_index["kind"].to_numpy(),
        channels_last=args.channels_last,
    )
    # The router has already made the clean/fake decision inside the measured
    # forward path.  Do not silently add a second classifier gate here.
    best = tune_thresholds(stats, cls_thresholds=np.array([0.0]))
    result = {
        **best,
        "fake_threshold": args.fake_threshold,
        "obvious_threshold": args.obvious_threshold,
        "n_validation": len(val_index),
    }
    (output / "best.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        output / "validation_stats.npz",
        thresholds=stats.thresholds, dice=stats.dice, area=stats.area,
        label=stats.label, cls_prob=stats.cls_prob, kind=stats.kind,
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
