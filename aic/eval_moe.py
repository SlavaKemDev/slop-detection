"""One-shot evaluation of a frozen deployment policy on untouched holdout."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import DatasetConfig, ManipulationDataset, encoder_preprocessing
from .engine import EPS, FPR_AREA_THRESHOLD, seed_worker, set_seed
from .index import build_index, describe_three_way_split, make_three_way_split
from .moe import EXPERT_SIZE, ROUTE_NAMES
from .moe_policy import DeploymentPolicy, postprocess_probability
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
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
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
    model = build_from_checkpoints(args).to(device).eval()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    policy = DeploymentPolicy.load(args.deployment_config)
    amp_dtype = (torch.bfloat16 if device == "cuda" and
                 torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)

    dice_rows, area_rows, label_rows, route_rows = [], [], [], []
    route_counts: Counter[str] = Counter()
    for batch in tqdm(loader, desc="moe-holdout"):
        image = batch["image"].to(device, non_blocking=True)
        forensic = batch["forensic_image"].to(device, non_blocking=True)
        if args.channels_last:
            image = image.to(memory_format=torch.channels_last)
            forensic = forensic.to(memory_format=torch.channels_last)
        with torch.autocast(
            device_type=device, dtype=amp_dtype, enabled=device == "cuda"
        ):
            mask_logits, _, routes = model(
                image, forensic_image=forensic, return_route=True
            )
        probabilities = torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0]
        routes = routes.cpu().tolist()
        for i, (probability, route) in enumerate(zip(probabilities, routes)):
            height, width = int(batch["orig_h"][i]), int(batch["orig_w"][i])
            prediction = postprocess_probability(
                probability, route, height, width, policy
            )
            gt = dataset.load_native_mask(int(batch["index"][i]), (height, width))
            intersection = int((prediction & gt).sum())
            dice_rows.append(
                2 * intersection / (int(prediction.sum()) + int(gt.sum()) + EPS)
            )
            area_rows.append(float(prediction.mean()))
            label_rows.append(float(batch["label"][i]))
            route_rows.append(route)
            route_counts[ROUTE_NAMES[route]] += 1

    dice = np.asarray(dice_rows)
    area = np.asarray(area_rows)
    labels = np.asarray(label_rows) > 0.5
    routes = np.asarray(route_rows)
    kinds = holdout["kind"].to_numpy()
    official_negative = (~labels) & (kinds == "stage1_neg")
    dice_positive = float(dice[labels].mean()) if labels.any() else 0.0
    fpr_negative = float((area[official_negative] >= FPR_AREA_THRESHOLD).mean()) \
        if official_negative.any() else 0.0
    specificity = 1.0 - fpr_negative
    aic = (2 * dice_positive * specificity / (dice_positive + specificity)
           if dice_positive + specificity > 0 else 0.0)
    result = {
        "aic": aic,
        "dice_pos": dice_positive,
        "fpr_neg": fpr_negative,
        "fake_recall": float((routes[labels] != 0).mean()) if labels.any() else 0.0,
        "routes": dict(route_counts),
        "n_holdout": len(holdout),
        "selection_performed": False,
        "deployment_policy": vars(policy),
    }
    (output / "holdout.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
