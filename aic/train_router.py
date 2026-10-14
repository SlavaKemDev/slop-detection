"""Train the standalone clean/subtle/obvious router for MoE v6."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import RouterDataset
from .engine import cosine_scheduler_with_warmup, seed_worker, set_seed
from .index import build_index, describe_three_way_split, make_three_way_split
from .model import ModelEma
from .moe import (
    EXPERT_SIZE,
    ROUTER_SIZE,
    ROUTE_OBVIOUS,
    ROUTE_SUBTLE,
    ImageRouter,
    routing_targets,
)
from .sources import make_source

ROUTER_ARCHITECTURE_VERSION = 6
ROUTER_OBJECTIVE_VERSION = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--mask-data", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--router-size", type=int, default=ROUTER_SIZE)
    parser.add_argument("--image-size", type=int, default=EXPERT_SIZE,
                        help="shared RGB view before the router's internal downsample")
    parser.add_argument("--augmentation-size", type=int, default=1024)
    parser.add_argument("--subtle-threshold", type=float, default=0.08)
    parser.add_argument("--expert-weight", type=float, default=1.0)
    parser.add_argument("--clean-sample-fraction", type=float, default=0.5)
    parser.add_argument("--threshold-grid-min", type=float, default=0.05)
    parser.add_argument("--threshold-grid-max", type=float, default=0.95)
    parser.add_argument("--threshold-grid-step", type=float, default=0.025)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epoch-samples", type=int, default=60_000)
    parser.add_argument("--val-ratio", type=float, default=0.06)
    parser.add_argument("--holdout-ratio", type=float, default=0.06)
    parser.add_argument("--stage1-neg-val-ratio", type=float, default=0.20)
    parser.add_argument("--stage1-neg-holdout-ratio", type=float, default=0.20)
    parser.add_argument("--holdout-generators", default=None)
    parser.add_argument("--aug-preset", default="mild_freq")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    if not 0 < args.subtle_threshold < 1:
        parser.error("--subtle-threshold must be in (0, 1)")
    if args.expert_weight < 0:
        parser.error("--expert-weight must be non-negative")
    if not 0 < args.clean_sample_fraction < 1:
        parser.error("--clean-sample-fraction must be in (0, 1)")
    if not (0 <= args.threshold_grid_min < args.threshold_grid_max <= 1):
        parser.error("router threshold grid must lie inside [0, 1]")
    if args.threshold_grid_step <= 0:
        parser.error("--threshold-grid-step must be positive")
    return args


def _targets(index, subtle_threshold: float) -> torch.Tensor:
    labels = torch.as_tensor(index["label"].to_numpy(np.float32))
    areas = torch.as_tensor(pd.to_numeric(
        index["area_frac"], errors="coerce"
    ).fillna(0).to_numpy(np.float32))
    return routing_targets(labels, areas, subtle_threshold)


def _sampler(
    targets: torch.Tensor,
    samples: int,
    seed: int,
    clean_fraction: float,
) -> WeightedRandomSampler:
    counts = torch.bincount(targets, minlength=3).clamp_min(1).float()
    fake_fraction = 1.0 - clean_fraction
    target_mass = torch.tensor(
        [clean_fraction, fake_fraction / 2, fake_fraction / 2], dtype=torch.float32
    )
    weights = (target_mass / counts)[targets]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights.double(), samples, replacement=True,
                                 generator=generator)


def _optimizer(model: torch.nn.Module, args: argparse.Namespace, device: str):
    kwargs = dict(lr=args.lr, weight_decay=args.weight_decay)
    if device == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(model.parameters(), **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(model.parameters(), **kwargs)


def _loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    labels: torch.Tensor,
    expert_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Hierarchical objective: balanced clean/fake, then conditional expert."""
    fake_logit = torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0]
    fake_loss = F.binary_cross_entropy_with_logits(fake_logit, labels)
    positive = labels >= 0.5
    if positive.any():
        expert_loss = F.cross_entropy(logits[positive, 1:], targets[positive] - 1)
    else:
        expert_loss = logits[:, 1:].sum() * 0.0
    total = fake_loss + expert_weight * expert_loss
    return total, {
        "loss": float(total.detach()),
        "fake_loss": float(fake_loss.detach()),
        "expert_loss": float(expert_loss.detach()),
    }


def _routing_metrics(
    probability: torch.Tensor,
    truth: torch.Tensor,
    official_negative: torch.Tensor,
    fake_threshold: float,
    obvious_threshold: float,
    *,
    include_confusion: bool = True,
) -> tuple[dict[str, object], torch.Tensor]:
    fake_probability = probability[:, 1:].sum(dim=1)
    conditional_obvious = probability[:, 2] / fake_probability.clamp_min(1e-12)
    prediction = torch.zeros(len(probability), dtype=torch.long)
    fake = fake_probability >= fake_threshold
    prediction[fake & (conditional_obvious < obvious_threshold)] = ROUTE_SUBTLE
    prediction[fake & (conditional_obvious >= obvious_threshold)] = ROUTE_OBVIOUS
    positive = truth != 0
    fake_recall = float((prediction[positive] != 0).float().mean()) if positive.any() else 0.0
    clean_specificity = float((prediction[official_negative] == 0).float().mean()) \
        if official_negative.any() else 0.0
    expert_accuracy = float((prediction[positive] == truth[positive]).float().mean()) \
        if positive.any() else 0.0
    values = (fake_recall, clean_specificity, expert_accuracy)
    score = 3.0 / sum(1.0 / max(value, 1e-8) for value in values)
    metrics: dict[str, object] = {
        "router_score": score,
        "fake_recall": fake_recall,
        "clean_specificity": clean_specificity,
        "expert_accuracy": expert_accuracy,
        "fake_threshold": fake_threshold,
        "obvious_threshold": obvious_threshold,
        "mean_p_clean": float(probability[:, 0].mean()),
    }
    if include_confusion:
        confusion = torch.zeros(3, 3, dtype=torch.long)
        for actual, predicted in zip(truth, prediction):
            confusion[actual, predicted] += 1
        metrics["confusion"] = confusion.tolist()
    return metrics, prediction


def _tune_router_thresholds(
    probability: torch.Tensor,
    truth: torch.Tensor,
    official_negative: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[dict[str, object], torch.Tensor]:
    values = np.arange(
        args.threshold_grid_min,
        args.threshold_grid_max + args.threshold_grid_step / 2,
        args.threshold_grid_step,
    )
    best_metrics: dict[str, object] | None = None
    best_prediction: torch.Tensor | None = None
    for fake_threshold in values:
        for obvious_threshold in values:
            metrics, prediction = _routing_metrics(
                probability, truth, official_negative,
                float(fake_threshold), float(obvious_threshold),
                include_confusion=False,
            )
            if (best_metrics is None or
                    float(metrics["router_score"]) > float(best_metrics["router_score"])):
                best_metrics, best_prediction = metrics, prediction
    assert best_metrics is not None and best_prediction is not None
    return _routing_metrics(
        probability, truth, official_negative,
        float(best_metrics["fake_threshold"]),
        float(best_metrics["obvious_threshold"]),
    )


@torch.no_grad()
def _validate(model, loader, args: argparse.Namespace, device: str, amp_dtype
              ) -> tuple[dict[str, object], torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    probabilities = []
    targets = []
    official_negatives = []
    sample_indices = []
    for batch in loader:
        valid = batch["valid"].bool()
        if not valid.any():
            continue
        image = batch["image"][valid].to(device, non_blocking=True)
        if args.channels_last:
            image = image.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            logits = model(image)
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu())
        targets.append(routing_targets(
            batch["label"][valid], batch["area_frac"][valid], args.subtle_threshold
        ))
        official_negatives.append(batch["official_negative"][valid].bool())
        sample_indices.append(batch["index"][valid].long())
    if not probabilities:
        raise RuntimeError("router validation has no readable images")
    probability = torch.cat(probabilities)
    truth = torch.cat(targets).cpu()
    official_negative = torch.cat(official_negatives)
    metrics, prediction = _tune_router_thresholds(
        probability, truth, official_negative, args
    )
    return metrics, prediction, probability, torch.cat(sample_indices)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output = Path(args.out).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    full_index = build_index(args.index, seed=args.seed)
    names = ([value.strip() for value in args.holdout_generators.split(",") if value.strip()]
             if args.holdout_generators else None)
    train_index, val_index, holdout_index = make_three_way_split(
        full_index, val_ratio=args.val_ratio, holdout_ratio=args.holdout_ratio,
        seed=args.seed, stage1_neg_val_ratio=args.stage1_neg_val_ratio,
        stage1_neg_holdout_ratio=args.stage1_neg_holdout_ratio,
        holdout_generators=names,
    )
    print(describe_three_way_split(train_index, val_index, holdout_index), flush=True)
    train_index.to_csv(output / "train_split.csv", index=False)
    val_index.to_csv(output / "val_split.csv", index=False)
    holdout_index[["group"]].drop_duplicates().to_csv(
        output / "sealed_holdout_groups.csv", index=False
    )

    source = make_source(args.data)
    mask_source = make_source(args.mask_data)
    train_dataset = RouterDataset(
        train_index, source, mask_source, size=args.image_size, train=True,
        augmentation_size=args.augmentation_size, aug_preset=args.aug_preset,
        seed=args.seed,
    )
    val_dataset = RouterDataset(
        val_index, source, mask_source, size=args.image_size, train=False,
        augmentation_size=None, seed=args.seed,
    )
    train_targets = _targets(train_index, args.subtle_threshold)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=_sampler(
            train_targets, args.epoch_samples, args.seed, args.clean_sample_fraction
        ),
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = (torch.bfloat16 if device == "cuda" and
                 torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)
    model = ImageRouter(input_size=args.router_size).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEma(model, args.ema_decay) if args.ema_decay else None
    optimizer = _optimizer(model, args, device)
    total_steps = len(train_loader) * args.epochs
    scheduler = cosine_scheduler_with_warmup(
        optimizer, total_steps, round(total_steps * args.warmup_ratio), kind="cosine"
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda" and amp_dtype == torch.float16)

    history: list[dict[str, object]] = []
    start_epoch, best_score = 1, -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (checkpoint.get("architecture_version") != ROUTER_ARCHITECTURE_VERSION or
                checkpoint.get("objective_version") != ROUTER_OBJECTIVE_VERSION or
                checkpoint.get("component") != "router"):
            raise ValueError("incompatible router checkpoint")
        saved = checkpoint.get("args", {})
        for key in (
            "router_size", "image_size", "subtle_threshold", "val_ratio",
            "holdout_ratio", "stage1_neg_val_ratio", "stage1_neg_holdout_ratio",
            "expert_weight", "clean_sample_fraction", "threshold_grid_min",
            "threshold_grid_max", "threshold_grid_step",
        ):
            if saved.get(key) != getattr(args, key):
                raise ValueError(f"router resume changes {key}")
        model.load_state_dict(checkpoint["model"])
        if ema is not None:
            if not checkpoint.get("ema"):
                raise ValueError("EMA-enabled router resume requires EMA state")
            ema.module.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint.get("history", [])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = max((float(row["router_score"]) for row in history), default=-1.0)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = {"loss": 0.0, "fake_loss": 0.0, "expert_loss": 0.0}
        started = time.time()
        processed_batches = 0
        for batch in train_loader:
            valid = batch["valid"].bool()
            if not valid.any():
                continue
            image = batch["image"][valid].to(device, non_blocking=True)
            labels = batch["label"][valid].to(device, non_blocking=True)
            areas = batch["area_frac"][valid].to(device, non_blocking=True)
            if args.channels_last:
                image = image.to(memory_format=torch.channels_last)
            targets = routing_targets(labels, areas, args.subtle_threshold)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
                logits = model(image)
                loss, parts = _loss(logits, targets, labels, args.expert_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            for key in running:
                running[key] += parts[key]
            processed_batches += 1
        for key in running:
            running[key] /= max(1, processed_batches)

        metrics, route_prediction, route_probability, route_indices = _validate(
            ema.module if ema is not None else model, val_loader, args, device, amp_dtype,
        )
        record = {"epoch": epoch, **running, **metrics,
                  "seconds": round(time.time() - started, 1)}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        state = {
            "architecture_version": ROUTER_ARCHITECTURE_VERSION,
            "objective_version": ROUTER_OBJECTIVE_VERSION,
            "component": "router",
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.module.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "args": vars(args),
            "best": metrics,
        }
        torch.save(state, output / "last.pth")
        if float(metrics["router_score"]) > best_score:
            best_score = float(metrics["router_score"])
            torch.save(state, output / "best.pth")
            route_manifest = val_index.iloc[route_indices.numpy()][
                ["img_path", "group", "label", "kind"]
            ].reset_index(drop=True)
            route_manifest["predicted_route"] = route_prediction.numpy()
            probabilities = route_probability.numpy()
            route_manifest["p_clean"] = probabilities[:, 0]
            route_manifest["p_subtle"] = probabilities[:, 1]
            route_manifest["p_obvious"] = probabilities[:, 2]
            route_manifest.to_csv(output / "calibration_routes.csv", index=False)
            (output / "best.json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        (output / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
