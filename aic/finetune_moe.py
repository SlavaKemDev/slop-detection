"""Hard top-1 expert finetuning initialized from a completed MoE v6 run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import (DatasetConfig, ManipulationDataset, RouterDataset,
                   encoder_preprocessing, make_balanced_sampler)
from .engine import (collect_val_stats, cosine_scheduler_with_warmup, memory_report,
                     seed_worker, set_seed, tqdm, tune_thresholds)
from .index import build_index, describe_three_way_split, make_three_way_split
from .losses import SegmentationLoss
from .model import ModelEma
from .moe import (EXPERT_SIZE, MOE_ARCHITECTURE_VERSION, MOE_OBJECTIVE_VERSION,
                  NUM_EXPERTS, ROUTER_SIZE, SoftToHardMoE, _split_expert_output,
                  build_moe, checkpoint_state)
from .moe_monitoring import (log_fixed_samples, save_fixed_samples,
                             select_fixed_samples, validation_slices)
from .run_data import resolve_train_data
from .sources import make_source
from .tracking import CometTracker
from .train_moe import _router_metrics, _upload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--data", default=None)
    parser.add_argument("--mask-data", default=None)
    parser.add_argument("--index", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--run-name", default="slava-moe-v6-finetune")
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--extract-workers", type=int, default=8)
    parser.add_argument("--prepare-workers", type=int, default=8)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--no-auto-data", action="store_true")

    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--init-use-ema", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--active-experts", nargs="+", type=int, default=[0, 2])
    parser.add_argument("--route-loss-reduction", choices=["balanced", "natural"],
                        default="balanced")
    parser.add_argument("--route-sampling", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--route-batch-size", type=int, default=64)
    parser.add_argument("--evaluate-initial", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--num-experts", type=int, default=NUM_EXPERTS)
    parser.add_argument("--size", type=int, default=EXPERT_SIZE)
    parser.add_argument("--forensic-size", type=int, default=EXPERT_SIZE)
    parser.add_argument("--router-size", type=int, default=ROUTER_SIZE)

    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accumulation", type=int, default=3)
    parser.add_argument("--epoch-samples", type=int, default=50_000)
    parser.add_argument("--expert-lr", type=float, default=1.5e-5)
    parser.add_argument("--encoder-lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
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
    parser.add_argument("--augmentation-size", type=int, default=1024)
    parser.add_argument("--soft-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--validation-progress", action=argparse.BooleanOptionalAction,
                        default=True)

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

    parser.add_argument("--comet", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--comet-project", default="aic-digital-detective")
    parser.add_argument("--comet-workspace", default=None)
    parser.add_argument("--comet-name", default=None)
    parser.add_argument("--comet-mode", choices=["auto", "online", "offline", "disabled"],
                        default="auto")
    parser.add_argument("--comet-tags", nargs="*", default=[])
    parser.add_argument("--comet-log-checkpoints", action="store_true")
    parser.add_argument("--comet-samples-per-class", type=int, default=1)
    parser.add_argument("--hf-repo", default=None)
    args = parser.parse_args()

    if args.num_experts != NUM_EXPERTS:
        parser.error(f"v6 requires exactly {NUM_EXPERTS} experts")
    if (args.size, args.forensic_size, args.router_size) != (
            EXPERT_SIZE, EXPERT_SIZE, ROUTER_SIZE):
        parser.error("v6 has a fixed 576/576 expert and 352 router contract")
    active = tuple(dict.fromkeys(args.active_experts))
    if len(active) < 2 or any(index < 0 or index >= NUM_EXPERTS for index in active):
        parser.error("--active-experts must contain at least two valid unique experts")
    args.active_experts = list(active)
    if args.batch_size < 1 or args.grad_accumulation < 1 or args.epochs < 1:
        parser.error("epochs, batch size and gradient accumulation must be positive")
    if args.route_batch_size < 1:
        parser.error("--route-batch-size must be positive")
    if not 0 <= args.neg_fraction <= 1:
        parser.error("--neg-fraction must be in [0, 1]")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be in [0, 1)")
    return args


def _validate_checkpoint(checkpoint: dict, args: argparse.Namespace) -> None:
    if (checkpoint.get("architecture_version") != MOE_ARCHITECTURE_VERSION or
            checkpoint.get("objective_version") != MOE_OBJECTIVE_VERSION or
            checkpoint.get("component") != "soft_to_hard_moe" or
            checkpoint.get("num_experts") != NUM_EXPERTS):
        raise ValueError("incompatible MoE v6 checkpoint")
    saved = checkpoint.get("args", {})
    for key in ("num_experts", "size", "forensic_size", "router_size"):
        if saved.get(key) != getattr(args, key):
            raise ValueError(f"checkpoint {key}={saved.get(key)!r}, expected {getattr(args, key)!r}")


def _freeze_routing(model: SoftToHardMoE, active_experts: list[int]) -> None:
    model.set_active_experts(active_experts)
    model.router.requires_grad_(False)
    for index, expert in enumerate(model.experts):
        expert.requires_grad_(index in active_experts)


def _restore_frozen_eval_mode(model: SoftToHardMoE) -> None:
    """Keep frozen BatchNorm statistics fixed after the parent enters train mode."""
    model.router.eval()
    for index, expert in enumerate(model.experts):
        if index not in model.active_experts:
            expert.eval()


def _optimizer(model: SoftToHardMoE, args: argparse.Namespace, device: str):
    encoder, rest = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (encoder if ".net.encoder." in name else rest).append(parameter)
    groups = [
        {"name": "active_expert_encoder", "params": encoder, "lr": args.encoder_lr},
        {"name": "active_expert_rest", "params": rest, "lr": args.expert_lr},
    ]
    if not encoder or not rest:
        raise RuntimeError("finetune optimizer did not find both expert parameter groups")
    print("optimizer groups: " + ", ".join(
        f"{group['name']}={group['lr']:.2e} ({len(group['params'])} tensors)"
        for group in groups
    ), flush=True)
    kwargs = {"lr": args.expert_lr, "weight_decay": args.weight_decay}
    if device == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(groups, **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(groups, **kwargs)


def _split_fingerprint(index: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for path in index["img_path"].astype(str):
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


@torch.no_grad()
def _cached_routes(
    model: SoftToHardMoE,
    index: pd.DataFrame,
    image_source,
    mask_source,
    interpolation: int,
    log_dir: Path,
    args: argparse.Namespace,
    device: str,
    amp_dtype,
) -> torch.Tensor:
    """Route every unaugmented training image once and reuse that assignment."""
    cache_path = log_dir / "train_routes.npz"
    fingerprint = _split_fingerprint(index)
    source_stat = Path(args.init_checkpoint).stat()
    source_signature = f"{Path(args.init_checkpoint).resolve()}:{source_stat.st_size}:{source_stat.st_mtime_ns}"
    if cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        active = tuple(int(value) for value in cached["active_experts"].tolist())
        if (str(cached["fingerprint"].item()) == fingerprint
                and str(cached["source_signature"].item()) == source_signature
                and active == tuple(args.active_experts)
                and len(cached["routes"]) == len(index)):
            routes = torch.from_numpy(cached["routes"].astype(np.int64, copy=False))
            print(f"loaded cached hard routes from {cache_path}", flush=True)
            return routes
        raise ValueError(f"stale route cache does not match this run: {cache_path}")

    dataset = RouterDataset(
        # Match deployment preprocessing exactly: RGB is first resized to the
        # expert's 576 input and only then resized by ImageRouter to 352.
        index, image_source, mask_source, size=args.size, train=False,
        seed=args.seed, interpolation=interpolation,
    )
    loader = DataLoader(
        dataset, batch_size=args.route_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
    )
    routes = torch.full((len(index),), -1, dtype=torch.long)
    model.eval()
    for batch in tqdm(
        loader, desc="cache train routes", leave=False,
        disable=not args.validation_progress,
    ):
        image = batch["image"].to(device, non_blocking=True)
        if args.channels_last:
            image = image.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            selected = model.route(image).cpu()
        routes[batch["index"].long()] = selected
    if bool((routes < 0).any()):
        raise RuntimeError("route cache is incomplete")
    if any(bool((routes == index).sum() == 0) for index in args.active_experts):
        raise RuntimeError(f"at least one active expert has no routed samples: {args.active_experts}")
    np.savez_compressed(
        cache_path, routes=routes.numpy(), fingerprint=np.asarray(fingerprint),
        source_signature=np.asarray(source_signature),
        active_experts=np.asarray(args.active_experts, dtype=np.int64),
    )
    counts = torch.bincount(routes, minlength=args.num_experts).tolist()
    print(f"cached hard routes at {cache_path}: {counts}", flush=True)
    return routes


def _route_balanced_sampler(
    index: pd.DataFrame,
    routes: torch.Tensor,
    args: argparse.Namespace,
):
    """Balance active routes, while preserving pos/neg balance within each."""
    labels = index["label"].to_numpy()
    route_array = routes.numpy()
    weights = np.zeros(len(index), dtype=np.float64)
    route_mass = 1.0 / len(args.active_experts)
    for expert_index in args.active_experts:
        in_route = route_array == expert_index
        strata = [
            (in_route & (labels == 1), 1.0 - args.neg_fraction),
            (in_route & (labels == 0), args.neg_fraction),
        ]
        available = [(selected, mass) for selected, mass in strata if selected.any()]
        if not available:
            raise RuntimeError(f"active expert {expert_index} has no training samples")
        normalization = sum(mass for _, mass in available)
        for selected, mass in available:
            values = np.ones(int(selected.sum()), dtype=np.float64)
            if mass == 1.0 - args.neg_fraction and args.small_boost > 0:
                area = pd.to_numeric(
                    index.loc[selected, "area_frac"], errors="coerce"
                ).fillna(0.1).to_numpy(np.float64)
                area = np.where(area > 0, area, 0.1)
                values *= np.clip((0.1 / area) ** args.small_boost, 1.0, 8.0)
            weights[selected] = route_mass * (mass / normalization) * values / values.sum()
    if not np.isclose(weights.sum(), 1.0):
        raise RuntimeError(f"invalid route sampler mass: {weights.sum()}")
    generator = torch.Generator().manual_seed(args.seed)
    return torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=args.epoch_samples or len(index), replacement=True,
        generator=generator,
    )
def _hard_route_loss(
    model: SoftToHardMoE,
    image: torch.Tensor,
    forensic: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
    criterion: SegmentationLoss,
    reduction: str,
    route: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Run only selected experts and normalize their objectives route-wise."""
    if route is None:
        with torch.no_grad():
            route = model.route(image)
    if any(bool((route == index).any()) for index in range(model.num_experts)
           if index not in model.active_experts):
        raise RuntimeError("training route selected an inactive expert")
    route_losses: list[torch.Tensor] = []
    route_parts: list[tuple[int, dict[str, float], int]] = []
    for expert_index in model.active_experts:
        indices = torch.nonzero(route == expert_index, as_tuple=False).flatten()
        if indices.numel() == 0:
            continue
        mask_logits, cls_logits, aux_logits, edge_logits = _split_expert_output(
            model.experts[expert_index](
                image.index_select(0, indices),
                forensic_image=forensic.index_select(0, indices),
            )
        )
        loss, parts = criterion(
            mask_logits, cls_logits, masks.index_select(0, indices),
            labels.index_select(0, indices), aux_logits, edge_logits,
        )
        route_losses.append(loss)
        route_parts.append((expert_index, parts, int(indices.numel())))
    if not route_losses:
        raise RuntimeError("router produced no active route")

    if reduction == "balanced":
        weights = [1.0 / len(route_losses)] * len(route_losses)
    else:
        total_samples = sum(count for _, _, count in route_parts)
        weights = [count / total_samples for _, _, count in route_parts]
    loss = sum(weight * value for weight, value in zip(weights, route_losses))
    keys = set().union(*(parts.keys() for _, parts, _ in route_parts))
    metrics = {
        key: sum(weight * parts.get(key, 0.0)
                 for weight, (_, parts, _) in zip(weights, route_parts))
        for key in keys
    }
    for expert_index, parts, _ in route_parts:
        metrics[f"expert_{expert_index}_loss"] = parts["total"]
    return loss, metrics, route


def _train_epoch(
    model, loader, criterion, optimizer, scheduler, scaler, device: str, amp_dtype,
    args: argparse.Namespace, optimizer_step: int, ema=None,
    tracker: CometTracker | None = None, epoch: int = 0,
    route_lookup: torch.Tensor | None = None,
) -> tuple[dict[str, float], int]:
    model.train()
    _restore_frozen_eval_mode(model)
    optimizer.zero_grad(set_to_none=True)
    metrics: dict[str, float] = {}
    route_counts = torch.zeros(model.num_experts, dtype=torch.long)
    batches = 0
    started = time.time()
    steps_in_epoch = math.ceil(len(loader) / args.grad_accumulation)
    for batch_index, batch in enumerate(loader):
        image = batch["image"].to(device, non_blocking=True)
        forensic = batch["forensic_image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        cached_route = (route_lookup[batch["index"].long()].to(device, non_blocking=True)
                        if route_lookup is not None else None)
        if args.channels_last:
            image = image.to(memory_format=torch.channels_last)
            forensic = forensic.to(memory_format=torch.channels_last)
        group_start = (batch_index // args.grad_accumulation) * args.grad_accumulation
        group_size = min(args.grad_accumulation, len(loader) - group_start)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            loss, parts, route = _hard_route_loss(
                model, image, forensic, masks, labels, criterion,
                args.route_loss_reduction, cached_route,
            )
            scaled_loss = loss / group_size
        scaler.scale(scaled_loss).backward()
        route_counts += torch.bincount(route.detach().cpu(), minlength=model.num_experts)
        batches += 1
        for key, value in parts.items():
            metrics[key] = metrics.get(key, 0.0) + float(value)

        end_group = ((batch_index + 1) % args.grad_accumulation == 0
                     or batch_index + 1 == len(loader))
        if end_group:
            if args.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    (parameter for parameter in model.parameters() if parameter.requires_grad),
                    args.grad_clip,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1
            if ema is not None:
                ema.update(model)
            local_step = math.ceil((batch_index + 1) / args.grad_accumulation)
            running = {key: value / batches for key, value in metrics.items()}
            total_routes = int(route_counts.sum())
            for index in range(model.num_experts):
                running[f"route_share_expert_{index}"] = (
                    float(route_counts[index]) / max(1, total_routes)
                )
            if tracker is not None and (
                    local_step % args.log_every == 0
                    or local_step == min(4, steps_in_epoch)):
                tracker.log_metrics(
                    {f"train/{key}": value for key, value in running.items()} | {
                        "train/lr_expert_encoder": optimizer.param_groups[0]["lr"],
                        "train/lr_expert_rest": optimizer.param_groups[1]["lr"],
                    }, step=optimizer_step, epoch=epoch,
                )
            if local_step % args.log_every == 0 or local_step == min(4, steps_in_epoch):
                elapsed = time.time() - started
                eta = elapsed / local_step * (steps_in_epoch - local_step)
                shares = "/".join(
                    f"{running[f'route_share_expert_{index}']:.2f}"
                    for index in model.active_experts
                )
                print(
                    f"  шаг {local_step}/{steps_in_epoch} loss={running['total']:.4f} "
                    f"routes={shares} осталось ~{eta / 60:.1f} мин", flush=True,
                )
    averaged = {key: value / max(1, batches) for key, value in metrics.items()}
    total_routes = int(route_counts.sum())
    for index in range(model.num_experts):
        averaged[f"train_route_share_expert_{index}"] = (
            float(route_counts[index]) / max(1, total_routes)
        )
    return averaged, optimizer_step


def _checkpoint_state(
    *, model, ema, optimizer, scheduler, scaler, args, history, epoch,
    optimizer_step, best, source_checkpoint: dict,
) -> dict:
    return {
        "architecture_version": MOE_ARCHITECTURE_VERSION,
        "objective_version": MOE_OBJECTIVE_VERSION,
        "component": "soft_to_hard_moe",
        "training_mode": "hard_top1_expert_finetune",
        "num_experts": args.num_experts,
        "active_experts": args.active_experts,
        "epoch": epoch,
        "optimizer_step": optimizer_step,
        "model": model.state_dict(),
        "ema": ema.module.state_dict() if ema is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "history": history,
        "args": vars(args),
        "best": best,
        "initialized_from": str(Path(args.init_checkpoint).expanduser().resolve()),
        "initialized_from_epoch": source_checkpoint.get("epoch"),
    }


def _save_best(out_dir: Path, state: dict, best: dict, routes: dict,
               stats) -> None:
    torch.save(state, out_dir / "best.pth")
    (out_dir / "best.json").write_text(
        json.dumps({**best, **routes}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / "validation_stats.npz", thresholds=stats.thresholds,
        dice=stats.dice, area=stats.area, label=stats.label,
        cls_prob=stats.cls_prob, kind=stats.kind,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.multiprocessing.set_sharing_strategy("file_system")
    source_path = Path(args.init_checkpoint).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"initial checkpoint not found: {source_path}")
    source_checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(source_checkpoint, dict):
        raise TypeError("initial MoE checkpoint must be a dictionary")
    _validate_checkpoint(source_checkpoint, args)

    resolved = resolve_train_data(
        project_root=args.project_root, data_root=args.data_root,
        image_root=args.data, mask_root=args.mask_data, index_path=args.index,
        no_auto_data=args.no_auto_data, download_workers=args.download_workers,
        extract_workers=args.extract_workers, prepare_workers=args.prepare_workers,
        keep_archives=args.keep_archives,
    )
    args.data = str(resolved.image_root)
    args.mask_data = str(resolved.mask_root)
    args.index = str(resolved.index_path)
    args.init_checkpoint = str(source_path)
    out_dir = (Path(args.out).expanduser().resolve() if args.out else
               resolved.paths.checkpoints / args.run_name)
    log_dir = (Path(args.log_dir).expanduser().resolve() if args.log_dir else
               resolved.paths.logs / args.run_name)
    if source_path.parent == out_dir:
        raise ValueError("finetune output must differ from the source checkpoint directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    config_text = json.dumps(vars(args), indent=2, ensure_ascii=False)
    (out_dir / "config.json").write_text(config_text, encoding="utf-8")
    (log_dir / "config.json").write_text(config_text, encoding="utf-8")

    comet_mode = "online" if args.comet_mode == "auto" else args.comet_mode
    tracker = CometTracker(
        enabled=args.comet, project_name=args.comet_project,
        workspace=args.comet_workspace, experiment_name=args.comet_name or args.run_name,
        mode=comet_mode, run_dir=log_dir,
        tags=["moe", "hard-top1-finetune", "frozen-router", *args.comet_tags],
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
        train_index = train_index.sample(
            args.limit_train, random_state=args.seed
        ).reset_index(drop=True)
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
    sample_datasets = ({
        "train": ManipulationDataset(
            train_index, image_source, mask_source,
            DatasetConfig(
                size=args.size, forensic_size=args.forensic_size, train=False,
                interpolation=preprocessing["interpolation"], seed=args.seed,
            ),
        ),
        "calibration": validation_dataset,
    } if tracker.enabled and fixed_samples else {})
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = (torch.bfloat16 if device == "cuda" and
                 torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)
    model = build_moe(
        encoder_weights=None, deep_supervision=True, num_experts=args.num_experts
    )
    model.load_state_dict(checkpoint_state(source_checkpoint, use_ema=args.init_use_ema))
    _freeze_routing(model, args.active_experts)
    model = model.to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    route_lookup = None
    if args.route_sampling:
        route_lookup = _cached_routes(
            model, train_index, image_source, mask_source,
            preprocessing["interpolation"], log_dir, args, device, amp_dtype,
        )
        sampler = _route_balanced_sampler(train_index, route_lookup, args)
    else:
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
        optimizer, total_optimizer_steps, round(total_optimizer_steps * args.warmup_ratio),
        kind=args.lr_schedule,
    )
    scaler = torch.amp.GradScaler(
        device, enabled=device == "cuda" and amp_dtype == torch.float16
    )
    history: list[dict] = []
    start_epoch, optimizer_step, best_aic = 1, 0, -1.0

    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not isinstance(resume, dict):
            raise TypeError("finetune resume checkpoint must be a dictionary")
        _validate_checkpoint(resume, args)
        if resume.get("training_mode") != "hard_top1_expert_finetune":
            raise ValueError("--resume requires a hard top-1 finetune checkpoint")
        if resume.get("args", {}).get("active_experts") != args.active_experts:
            raise ValueError("finetune resume changes active_experts")
        model.load_state_dict(resume["model"])
        if ema is not None:
            if not resume.get("ema"):
                raise ValueError("EMA-enabled resume requires EMA state")
            ema.module.load_state_dict(resume["ema"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        history = resume.get("history", [])
        start_epoch = int(resume["epoch"]) + 1
        optimizer_step = int(resume.get(
            "optimizer_step", optimizer_steps_per_epoch * (start_epoch - 1)
        ))
        best_aic = max((float(row["aic"]) for row in history), default=-1.0)

    print(
        f"initialized_from={source_path} epoch={source_checkpoint.get('epoch')} "
        f"active_experts={args.active_experts}; router and inactive experts frozen; "
        f"device={device}, amp={amp_dtype}, {memory_report('после MoE')}", flush=True,
    )
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 3)

    def evaluate(epoch: int):
        evaluation_model = ema.module if ema is not None else model
        stats = collect_val_stats(
            evaluation_model, validation_loader, device, thresholds, amp_dtype,
            kind=validation_index["kind"].to_numpy(), channels_last=args.channels_last,
            desc=f"calibration epoch {epoch}",
            show_progress=args.validation_progress,
        )
        best = tune_thresholds(stats)
        best.update(validation_slices(stats, best, validation_index))
        routes = _router_metrics(
            evaluation_model, validation_loader, device, amp_dtype, args.channels_last,
            show_progress=args.validation_progress,
            desc=f"router stats epoch {epoch}",
        )
        log_fixed_samples(
            evaluation_model, sample_datasets, fixed_samples, tracker,
            device=device, amp_dtype=amp_dtype, channels_last=args.channels_last,
            epoch=epoch, best=best,
        )
        return evaluation_model, stats, best, routes

    if args.evaluate_initial and start_epoch == 1:
        _, stats, best, routes = evaluate(0)
        record = {"epoch": 0, "phase": "initial", **best, **routes, "seconds": 0.0}
        history.append(record)
        best_aic = float(best["aic"])
        state = _checkpoint_state(
            model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, args=args, history=history, epoch=0,
            optimizer_step=optimizer_step, best=best, source_checkpoint=source_checkpoint,
        )
        torch.save(state, out_dir / "last.pth")
        _save_best(out_dir, state, best, routes, stats)
        (out_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(record, ensure_ascii=False), flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        losses, optimizer_step = _train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device, amp_dtype, args, optimizer_step, ema,
            tracker=tracker, epoch=epoch, route_lookup=route_lookup,
        )
        _, stats, best, routes = evaluate(epoch)
        record = {
            "epoch": epoch, "phase": "finetune", **losses, **best, **routes,
            "seconds": round(time.time() - started, 1),
        }
        history.append(record)
        tracker.log_metrics(
            {f"epoch/{key}": value for key, value in record.items()
             if isinstance(value, (int, float))}, epoch=epoch,
        )
        print(json.dumps(record, ensure_ascii=False), flush=True)
        state = _checkpoint_state(
            model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, args=args, history=history, epoch=epoch,
            optimizer_step=optimizer_step, best=best, source_checkpoint=source_checkpoint,
        )
        torch.save(state, out_dir / "last.pth")
        if float(best["aic"]) > best_aic:
            best_aic = float(best["aic"])
            _save_best(out_dir, state, best, routes, stats)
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
        f"checkpoint: {out_dir / 'best.pth'}", flush=True,
    )
    if args.hf_repo:
        _upload(out_dir, args.hf_repo)


if __name__ == "__main__":
    main()
