"""Joint dense-to-sparse training for the three-expert MoE v6."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import DatasetConfig, ManipulationDataset, encoder_preprocessing, make_balanced_sampler
from .engine import (collect_val_stats, cosine_scheduler_with_warmup, memory_report,
                     seed_worker, set_seed, tqdm, tune_thresholds)
from .index import build_index, describe_three_way_split, make_three_way_split
from .losses import SegmentationLoss
from .model import ModelEma
from .moe import (EXPERT_SIZE, MOE_ARCHITECTURE_VERSION, MOE_OBJECTIVE_VERSION,
                  NUM_EXPERTS, ROUTER_SIZE, SoftToHardMoE, build_moe)
from .moe_monitoring import (log_fixed_samples, save_fixed_samples,
                             select_fixed_samples, validation_slices)
from .moe_training import RoutingScheduleConfig, moe_loss, schedule_at
from .run_data import resolve_train_data
from .sources import make_source
from .tracking import CometTracker

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--data", default=None,
                        help="explicit image root; omitted means auto-download")
    parser.add_argument("--mask-data", default=None)
    parser.add_argument("--index", default=None,
                        help="explicit prepared index; omitted means auto-prepare")
    parser.add_argument("--out", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--run-name", default="slava-moe-v6")
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--extract-workers", type=int, default=8)
    parser.add_argument("--prepare-workers", type=int, default=8)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--no-auto-data", action="store_true")
    parser.add_argument("--num-experts", type=int, default=NUM_EXPERTS)
    parser.add_argument("--size", type=int, default=EXPERT_SIZE)
    parser.add_argument("--forensic-size", type=int, default=EXPERT_SIZE)
    parser.add_argument("--router-size", type=int, default=ROUTER_SIZE)
    parser.add_argument("--augmentation-size", type=int, default=1024)
    parser.add_argument("--encoder-weights", default="imagenet")

    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--epoch-samples", type=int, default=30_000)
    parser.add_argument("--expert-lr", type=float, default=2e-4)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.2)
    parser.add_argument("--router-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lr-schedule", choices=["cosine", "linear", "constant", "wsd"],
                        default="cosine")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neg-fraction", type=float, default=0.10)
    parser.add_argument("--no-src-negatives", action="store_true")
    parser.add_argument("--src-negative-limit", type=int, default=None)
    parser.add_argument("--small-boost", type=float, default=0.0)
    parser.add_argument("--aug-preset", default="mild_freq")
    parser.add_argument("--soft-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=20)

    parser.add_argument("--val-ratio", type=float, default=0.06)
    parser.add_argument("--holdout-ratio", type=float, default=0.06)
    parser.add_argument("--stage1-neg-val-ratio", type=float, default=0.20)
    parser.add_argument("--stage1-neg-holdout-ratio", type=float, default=0.20)
    parser.add_argument("--holdout-generators", default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)

    parser.add_argument("--cls-weight", type=float, default=0.5)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--lovasz-weight", type=float, default=0.5)
    parser.add_argument("--aux-weight", type=float, default=0.25)
    parser.add_argument("--edge-weight", type=float, default=0.2)
    parser.add_argument("--positive-only-mask-loss", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--negative-area-weight", type=float, default=0.1)
    parser.add_argument("--negative-area-target", type=float, default=0.005)
    parser.add_argument("--boundary-radius", type=int, default=2)

    parser.add_argument("--temperature-start", type=float, default=2.0)
    parser.add_argument("--temperature-end", type=float, default=0.25)
    parser.add_argument("--temperature-start-fraction", type=float, default=0.30)
    parser.add_argument("--temperature-end-fraction", type=float, default=0.95)
    parser.add_argument("--balance-weight", type=float, default=0.05)
    parser.add_argument("--balance-start-fraction", type=float, default=0.10)
    parser.add_argument("--balance-end-fraction", type=float, default=0.40)
    parser.add_argument("--balance-ema-decay", type=float, default=0.98)
    parser.add_argument("--balance-current-weight", type=float, default=0.50)
    parser.add_argument("--sharpness-weight", type=float, default=0.03)
    parser.add_argument("--sharpness-start-fraction", type=float, default=0.35)
    parser.add_argument("--sharpness-end-fraction", type=float, default=0.85)
    parser.add_argument("--hard-start-fraction", type=float, default=0.70)
    parser.add_argument("--hard-end-fraction", type=float, default=0.95)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--hf-repo", default=None)

    parser.add_argument("--comet", action=argparse.BooleanOptionalAction, default=None,
                        help="auto-enable when COMET_API_KEY is present")
    parser.add_argument("--comet-project", default="aic-digital-detective")
    parser.add_argument("--comet-workspace", default=None)
    parser.add_argument("--comet-name", default=None)
    parser.add_argument("--comet-mode", default="auto",
                        choices=["auto", "online", "offline", "disabled"])
    parser.add_argument("--comet-tags", nargs="*", default=[])
    parser.add_argument("--comet-log-checkpoints", action="store_true")
    parser.add_argument("--comet-samples-per-class", type=int, default=1)
    args = parser.parse_args()

    if args.num_experts != NUM_EXPERTS:
        parser.error(f"v6 requires exactly {NUM_EXPERTS} experts")
    if (args.size, args.forensic_size, args.router_size) != (
            EXPERT_SIZE, EXPERT_SIZE, ROUTER_SIZE):
        parser.error("v6 has a fixed 576/576 expert and 352 router contract")
    if args.batch_size < 1 or args.grad_accumulation < 1:
        parser.error("batch size and gradient accumulation must be positive")
    if not 0 <= args.balance_ema_decay < 1:
        parser.error("--balance-ema-decay must be in [0, 1)")
    if not 0 < args.balance_current_weight <= 1:
        parser.error("--balance-current-weight must be in (0, 1]")
    _schedule_config(args).validate()
    return args


def _schedule_config(args: argparse.Namespace) -> RoutingScheduleConfig:
    return RoutingScheduleConfig(**{
        field: getattr(args, field)
        for field in RoutingScheduleConfig.__dataclass_fields__
    })


def _optimizer(model: SoftToHardMoE, args: argparse.Namespace, device: str):
    groups: dict[str, list[torch.nn.Parameter]] = {
        "router": [], "expert_encoder": [], "expert_rest": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("router."):
            groups["router"].append(parameter)
        elif ".net.encoder." in name:
            groups["expert_encoder"].append(parameter)
        else:
            groups["expert_rest"].append(parameter)
    parameter_groups = [
        {"name": "router", "params": groups["router"], "lr": args.router_lr},
        {"name": "expert_encoder", "params": groups["expert_encoder"],
         "lr": args.expert_lr * args.encoder_lr_scale},
        {"name": "expert_rest", "params": groups["expert_rest"], "lr": args.expert_lr},
    ]
    print("optimizer groups: " + ", ".join(
        f"{group['name']}={group['lr']:.2e} ({len(group['params'])} tensors)"
        for group in parameter_groups
    ), flush=True)
    # A single optimizer deliberately owns router and all experts. Fused AdamW
    # is safe here because the supported training path keeps them on one GPU.
    kwargs = {"lr": args.expert_lr, "weight_decay": args.weight_decay}
    if device == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(parameter_groups, **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(parameter_groups, **kwargs)


@torch.no_grad()
def _router_metrics(
    model, loader, device: str, amp_dtype, channels_last: bool,
    *, show_progress: bool | None = None, desc: str = "router metrics",
) -> dict:
    model.eval()
    probability_rows = []
    progress_options = ({"disable": not show_progress}
                        if show_progress is not None else {})
    for batch in tqdm(loader, desc=desc, leave=False, **progress_options):
        image = batch["image"].to(device, non_blocking=True)
        if channels_last:
            image = image.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            probability_rows.append(torch.softmax(model.route_logits(image).float(), dim=1).cpu())
    probability = torch.cat(probability_rows)
    route = probability.argmax(dim=1)
    entropy = -(probability * probability.clamp_min(1e-8).log()).sum(dim=1) / math.log(
        probability.shape[1]
    )
    result = {
        "route_entropy": float(entropy.mean()),
        "route_max_probability": float(probability.max(dim=1).values.mean()),
    }
    for index in range(model.num_experts):
        result[f"route_share_expert_{index}"] = float((route == index).float().mean())
        result[f"mean_probability_expert_{index}"] = float(probability[:, index].mean())
    return result


def _train_epoch(
    model, loader, criterion, optimizer, scheduler, scaler, device: str, amp_dtype,
    args: argparse.Namespace, schedule_config: RoutingScheduleConfig,
    total_optimizer_steps: int, optimizer_step: int,
    running_usage: torch.Tensor, ema=None, tracker: CometTracker | None = None,
    epoch: int = 0,
) -> tuple[dict[str, float], int, torch.Tensor]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    metrics: dict[str, float] = {}
    batches = 0
    started = time.time()
    steps_in_epoch = math.ceil(len(loader) / args.grad_accumulation)
    for batch_index, batch in enumerate(loader):
        image = batch["image"].to(device, non_blocking=True)
        forensic = batch["forensic_image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        if args.channels_last:
            image = image.to(memory_format=torch.channels_last)
            forensic = forensic.to(memory_format=torch.channels_last)
        progress = optimizer_step / max(1, total_optimizer_steps - 1)
        route_schedule = schedule_at(progress, schedule_config)
        group_start = (batch_index // args.grad_accumulation) * args.grad_accumulation
        group_size = min(args.grad_accumulation, len(loader) - group_start)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            output = model.forward_dense(
                image, forensic_image=forensic,
                temperature=route_schedule.temperature,
                hard_mix=route_schedule.hard_mix,
            )
            current_usage = output.probabilities.mean(dim=0)
            balance_distribution = (
                (1.0 - args.balance_current_weight) * running_usage.detach()
                + args.balance_current_weight * current_usage
            )
            loss, parts = moe_loss(
                output, criterion, masks, labels, route_schedule,
                balance_probability=balance_distribution,
            )
            scaled_loss = loss / group_size
        scaler.scale(scaled_loss).backward()
        with torch.no_grad():
            running_usage.mul_(args.balance_ema_decay).add_(
                current_usage.detach(), alpha=1.0 - args.balance_ema_decay
            )
            running_usage.div_(running_usage.sum().clamp_min(1e-8))
        batches += 1
        for key, value in parts.items():
            metrics[key] = metrics.get(key, 0.0) + float(value)

        end_group = ((batch_index + 1) % args.grad_accumulation == 0
                     or batch_index + 1 == len(loader))
        if end_group:
            if args.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1
            if ema is not None:
                ema.update(model)
            local_step = math.ceil((batch_index + 1) / args.grad_accumulation)
            if tracker is not None and (
                    local_step % args.log_every == 0
                    or local_step == min(4, steps_in_epoch)):
                tracker.log_metrics(
                    {f"train/{key}": value / batches for key, value in metrics.items()}
                    | {
                        "train/lr_router": optimizer.param_groups[0]["lr"],
                        "train/lr_expert_encoder": optimizer.param_groups[1]["lr"],
                        "train/lr_expert_rest": optimizer.param_groups[2]["lr"],
                        "train/optimizer_progress": progress,
                    },
                    step=optimizer_step,
                    epoch=epoch,
                )
            if local_step % args.log_every == 0 or local_step == min(4, steps_in_epoch):
                elapsed = time.time() - started
                eta = elapsed / local_step * (steps_in_epoch - local_step)
                print(
                    f"  шаг {local_step}/{steps_in_epoch} "
                    f"loss={metrics['total'] / batches:.4f} "
                    f"H={metrics['route_uncertainty'] / batches:.3f} "
                    f"death={metrics['expert_death'] / batches:.3f} "
                    f"hard={route_schedule.hard_mix:.2f} "
                    f"осталось ~{eta / 60:.1f} мин",
                    flush=True,
                )
    averaged = {key: value / max(1, batches) for key, value in metrics.items()}
    for index, value in enumerate(running_usage.tolist()):
        averaged[f"usage_ema_expert_{index}"] = value
    return averaged, optimizer_step, running_usage


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.multiprocessing.set_sharing_strategy("file_system")
    resolved = resolve_train_data(
        project_root=args.project_root,
        data_root=args.data_root,
        image_root=args.data,
        mask_root=args.mask_data,
        index_path=args.index,
        no_auto_data=args.no_auto_data,
        download_workers=args.download_workers,
        extract_workers=args.extract_workers,
        prepare_workers=args.prepare_workers,
        keep_archives=args.keep_archives,
    )
    args.data = str(resolved.image_root)
    args.mask_data = str(resolved.mask_root)
    args.index = str(resolved.index_path)
    out_dir = (Path(args.out).expanduser().resolve() if args.out else
               resolved.paths.checkpoints / args.run_name)
    log_dir = (Path(args.log_dir).expanduser().resolve() if args.log_dir else
               resolved.paths.logs / args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    config_text = json.dumps(vars(args), indent=2, ensure_ascii=False)
    (out_dir / "config.json").write_text(config_text, encoding="utf-8")
    (log_dir / "config.json").write_text(config_text, encoding="utf-8")

    comet_mode = "online" if args.comet_mode == "auto" else args.comet_mode
    tracker = CometTracker(
        enabled=args.comet,
        project_name=args.comet_project,
        workspace=args.comet_workspace,
        experiment_name=args.comet_name or args.run_name,
        mode=comet_mode,
        run_dir=log_dir,
        tags=["moe", "soft-to-hard", "top1", "maxvit-576", *args.comet_tags],
        resume_existing=bool(args.resume),
    )
    tracker.log_parameters(vars(args))

    index = build_index(
        args.index, use_src_negatives=not args.no_src_negatives,
        src_negative_limit=args.src_negative_limit, seed=args.seed,
    )
    generators = ([item.strip() for item in args.holdout_generators.split(",") if item.strip()]
                  if args.holdout_generators else None)
    train_index, validation_index, holdout_index = make_three_way_split(
        index, val_ratio=args.val_ratio, holdout_ratio=args.holdout_ratio,
        seed=args.seed, stage1_neg_val_ratio=args.stage1_neg_val_ratio,
        stage1_neg_holdout_ratio=args.stage1_neg_holdout_ratio,
        holdout_generators=generators,
    )
    if args.limit_train and len(train_index) > args.limit_train:
        train_index = train_index.sample(args.limit_train, random_state=args.seed).reset_index(drop=True)
    if args.limit_val and len(validation_index) > args.limit_val:
        per_kind = max(1, args.limit_val // validation_index["kind"].nunique())
        validation_index = pd.concat([
            part.sample(min(len(part), per_kind), random_state=args.seed)
            for _, part in validation_index.groupby("kind")
        ]).reset_index(drop=True)
    train_index.to_csv(log_dir / "train_split.csv", index=False)
    validation_index.to_csv(log_dir / "validation_split.csv", index=False)
    holdout_index[["group"]].drop_duplicates().to_csv(
        log_dir / "sealed_holdout_groups.csv", index=False
    )
    print(describe_three_way_split(train_index, validation_index, holdout_index), flush=True)

    preprocessing = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")
    image_source, mask_source = make_source(args.data), make_source(args.mask_data)
    train_dataset = ManipulationDataset(
        train_index, image_source, mask_source,
        DatasetConfig(
            size=args.size, forensic_size=args.forensic_size, train=True,
            augmentation_size=args.augmentation_size, aug_preset=args.aug_preset,
            interpolation=preprocessing["interpolation"], soft_mask=args.soft_mask,
            seed=args.seed,
        ),
    )
    validation_dataset = ManipulationDataset(
        validation_index, image_source, mask_source,
        DatasetConfig(
            size=args.size, forensic_size=args.forensic_size, train=False,
            interpolation=preprocessing["interpolation"], seed=args.seed,
        ),
    )
    fixed_samples = select_fixed_samples(
        train_index, validation_index, args.comet_samples_per_class, args.seed
    )
    save_fixed_samples(fixed_samples, log_dir)
    sample_datasets: dict[str, ManipulationDataset] = {}
    if tracker.enabled and fixed_samples:
        sample_datasets = {
            "train": ManipulationDataset(
                train_index, image_source, mask_source,
                DatasetConfig(
                    size=args.size, forensic_size=args.forensic_size, train=False,
                    interpolation=preprocessing["interpolation"], seed=args.seed,
                ),
            ),
            "calibration": validation_dataset,
        }
    sampler = make_balanced_sampler(
        train_index, args.neg_fraction, args.seed, args.epoch_samples,
        small_boost=args.small_boost,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler,
        shuffle=sampler is None, num_workers=args.num_workers, pin_memory=True,
        drop_last=True, persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = (torch.bfloat16 if device == "cuda" and
                 torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)
    encoder_weights = None if args.resume or args.encoder_weights.lower() == "none" \
        else args.encoder_weights
    model = build_moe(
        encoder_weights=encoder_weights, deep_supervision=True,
        num_experts=args.num_experts,
    ).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEma(model, args.ema_decay) if args.ema_decay else None
    criterion = SegmentationLoss(
        bce_weight=args.bce_weight, dice_weight=args.dice_weight,
        cls_weight=args.cls_weight, aux_weight=args.aux_weight,
        edge_weight=args.edge_weight, lovasz_weight=args.lovasz_weight,
        positive_only_mask_loss=args.positive_only_mask_loss,
        negative_area_weight=args.negative_area_weight,
        negative_area_target=args.negative_area_target,
        boundary_radius=args.boundary_radius,
    )
    optimizer = _optimizer(model, args, device)
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / args.grad_accumulation)
    total_optimizer_steps = optimizer_steps_per_epoch * args.epochs
    scheduler = cosine_scheduler_with_warmup(
        optimizer, total_optimizer_steps,
        round(total_optimizer_steps * args.warmup_ratio), kind=args.lr_schedule,
    )
    scaler = torch.amp.GradScaler(
        device, enabled=device == "cuda" and amp_dtype == torch.float16
    )
    schedule_config = _schedule_config(args)
    running_usage = torch.full((args.num_experts,), 1.0 / args.num_experts, device=device)
    history: list[dict] = []
    start_epoch, optimizer_step, best_aic = 1, 0, -1.0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (checkpoint.get("architecture_version") != MOE_ARCHITECTURE_VERSION or
                checkpoint.get("objective_version") != MOE_OBJECTIVE_VERSION or
                checkpoint.get("component") != "soft_to_hard_moe"):
            raise ValueError("incompatible MoE checkpoint")
        saved = checkpoint.get("args", {})
        for key in (
            "num_experts", "size", "forensic_size", "router_size",
            "augmentation_size", "val_ratio", "holdout_ratio",
            "stage1_neg_val_ratio", "stage1_neg_holdout_ratio",
        ):
            if saved.get(key) != getattr(args, key):
                raise ValueError(f"MoE resume changes {key}")
        model.load_state_dict(checkpoint["model"])
        if ema is not None:
            if not checkpoint.get("ema"):
                raise ValueError("EMA-enabled resume requires EMA state")
            ema.module.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint.get("history", [])
        start_epoch = int(checkpoint["epoch"]) + 1
        optimizer_step = int(checkpoint.get("optimizer_step", optimizer_steps_per_epoch * (start_epoch - 1)))
        running_usage = checkpoint.get("running_usage", running_usage.cpu()).to(device)
        best_aic = max((float(row["aic"]) for row in history), default=-1.0)

    print(
        f"device={device}, amp={amp_dtype}, checkpoints={out_dir}, logs={log_dir}, "
        f"{memory_report('после MoE')}",
        flush=True,
    )
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 3)
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        losses, optimizer_step, running_usage = _train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device, amp_dtype, args, schedule_config,
            total_optimizer_steps, optimizer_step, running_usage, ema,
            tracker=tracker, epoch=epoch,
        )
        evaluation_model = ema.module if ema is not None else model
        stats = collect_val_stats(
            evaluation_model, validation_loader, device, thresholds, amp_dtype,
            kind=validation_index["kind"].to_numpy(), channels_last=args.channels_last,
        )
        best = tune_thresholds(stats)
        best.update(validation_slices(stats, best, validation_index))
        routes = _router_metrics(
            evaluation_model, validation_loader, device, amp_dtype, args.channels_last
        )
        log_fixed_samples(
            evaluation_model, sample_datasets, fixed_samples, tracker,
            device=device, amp_dtype=amp_dtype, channels_last=args.channels_last,
            epoch=epoch, best=best,
        )
        record = {
            "epoch": epoch, **losses, **best, **routes,
            "seconds": round(time.time() - started, 1),
        }
        history.append(record)
        tracker.log_metrics(
            {f"epoch/{key}": value for key, value in record.items()
             if isinstance(value, (int, float))},
            epoch=epoch,
        )
        print(json.dumps(record, ensure_ascii=False), flush=True)
        state = {
            "architecture_version": MOE_ARCHITECTURE_VERSION,
            "objective_version": MOE_OBJECTIVE_VERSION,
            "component": "soft_to_hard_moe",
            "num_experts": args.num_experts,
            "epoch": epoch,
            "optimizer_step": optimizer_step,
            "model": model.state_dict(),
            "ema": ema.module.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "running_usage": running_usage.cpu(),
            "history": history,
            "args": vars(args),
            "best": best,
        }
        torch.save(state, out_dir / "last.pth")
        if float(best["aic"]) > best_aic:
            best_aic = float(best["aic"])
            torch.save(state, out_dir / "best.pth")
            (out_dir / "best.json").write_text(
                json.dumps({**best, **routes}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            np.savez_compressed(
                out_dir / "validation_stats.npz",
                thresholds=stats.thresholds, dice=stats.dice, area=stats.area,
                label=stats.label, cls_prob=stats.cls_prob, kind=stats.kind,
            )
        (out_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if (out_dir / "best.json").is_file():
        tracker.log_asset(out_dir / "best.json")
        tracker.log_asset(out_dir / "history.json")
        tracker.log_asset(out_dir / "validation_stats.npz")
    if args.comet_log_checkpoints and (out_dir / "best.pth").is_file():
        tracker.log_asset(out_dir / "best.pth", name=f"{args.run_name}-best.pth")
    tracker.end()
    print(
        f"лучший hard top-1 validation AIC: {best_aic:.5f}; "
        f"checkpoint: {out_dir / 'best.pth'}",
        flush=True,
    )
    if args.hf_repo:
        _upload(out_dir, args.hf_repo)


def _upload(out_dir: Path, repository: str) -> None:
    import os

    token = os.environ.get("HF_WRITE_TOKEN")
    if not token:
        print("HF_WRITE_TOKEN not found; checkpoint upload skipped", flush=True)
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repository, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir), repo_id=repository, path_in_repo=out_dir.name
        )
    except Exception as exc:  # noqa: BLE001
        print(f"HuggingFace upload failed: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
