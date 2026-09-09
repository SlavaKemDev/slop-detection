"""Fine-tune one standalone heavy expert from scout route probabilities."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from aic.data import DatasetConfig, ManipulationDataset, encoder_preprocessing
from aic.engine import ValStats, collect_val_stats, cosine_scheduler_with_warmup, seed_worker, set_seed, tune_thresholds
from aic.losses import SegmentationLoss
from aic.model import ModelEma
from aic.moe import EXPERT_DECODER_CHANNELS, EXPERT_SIZE, build_expert
from aic.train import _validation_slices
from . import ARCHITECTURE_VERSION, EXPERT_COMPONENT
from .common import aligned_index_and_manifest, load_splits, save_splits
from .training import device_and_amp, make_optimizer, optimizer_steps, train_expert_epoch


def route_sampling_weights(index, manifest, role: str, overlap: float,
                           neg_fraction: float, small_boost: float) -> np.ndarray:
    if role not in {"generalist", "small"}:
        raise ValueError(f"unknown expert role {role}")
    if not 0 <= overlap <= 1 or not 0 < neg_fraction < 1:
        raise ValueError("overlap and neg_fraction must be probabilities")
    labels = index["label"].to_numpy() >= 0.5
    p_small = manifest["p_small"].to_numpy(np.float64)
    preference = p_small if role == "small" else 1.0 - p_small
    weights = np.where(labels, overlap + (1.0 - overlap) * preference, 1.0)
    if role == "small" and small_boost > 0:
        area = index["area_frac"].to_numpy(np.float64)
        boost = np.clip((0.1 / np.maximum(area, 1e-5)) ** small_boost, 1.0, 8.0)
        weights[labels] *= boost[labels]
    for selected, mass in ((labels, 1.0 - neg_fraction), (~labels, neg_fraction)):
        total = weights[selected].sum()
        if total <= 0:
            raise ValueError(f"empty sampling stratum for {role}")
        weights[selected] *= mass / total
    return weights


def _subset_stats(stats: ValStats, selected: np.ndarray) -> ValStats:
    return ValStats(
        thresholds=stats.thresholds,
        dice=stats.dice[selected], area=stats.area[selected],
        label=stats.label[selected], cls_prob=stats.cls_prob[selected],
        kind=stats.kind[selected] if stats.kind is not None else None,
    )


def run(config: dict, role: str) -> Path:
    if role not in {"generalist", "small"}:
        raise ValueError("role must be generalist or small")
    run_root = Path(config["paths"]["run_root"]).expanduser().resolve()
    out = run_root / "experts" / role
    out.mkdir(parents=True, exist_ok=True)
    expert_cfg = config["experts"]
    training = {**expert_cfg["training"], **expert_cfg.get(role, {})}
    seed = int(config["data"].get("seed", 42)) + (1 if role == "small" else 0)
    set_seed(seed)
    torch.multiprocessing.set_sharing_strategy("file_system")
    _, splits, image_source, mask_source = load_splits(config)
    train_index, calibration_index, holdout_index = splits
    save_splits(run_root, *splits)
    train_index, train_manifest = aligned_index_and_manifest(
        train_index, run_root / "manifests" / "train.csv"
    )
    calibration_index, calibration_manifest = aligned_index_and_manifest(
        calibration_index, run_root / "manifests" / "calibration.csv"
    )

    limit_train, limit_val = training.get("limit_train"), training.get("limit_val")
    if limit_train:
        selected = train_index.sample(min(int(limit_train), len(train_index)), random_state=seed).index
        train_index = train_index.loc[selected].reset_index(drop=True)
        train_manifest = train_manifest.loc[selected].reset_index(drop=True)
    if limit_val:
        selected = calibration_index.sample(min(int(limit_val), len(calibration_index)), random_state=seed).index
        calibration_index = calibration_index.loc[selected].reset_index(drop=True)
        calibration_manifest = calibration_manifest.loc[selected].reset_index(drop=True)

    preprocessing = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")
    train_dataset = ManipulationDataset(
        train_index, image_source, mask_source,
        DatasetConfig(
            size=EXPERT_SIZE, forensic_size=EXPERT_SIZE, train=True,
            augmentation_size=int(expert_cfg.get("augmentation_size", 1024)),
            aug_preset=training.get("aug_preset", "mild_freq"), seed=seed,
            interpolation=preprocessing["interpolation"],
            soft_mask=bool(training.get("soft_mask", True)),
        ),
    )
    calibration_dataset = ManipulationDataset(
        calibration_index, image_source, mask_source,
        DatasetConfig(size=EXPERT_SIZE, forensic_size=EXPERT_SIZE, train=False,
                      seed=seed, interpolation=preprocessing["interpolation"]),
    )
    weights = route_sampling_weights(
        train_index, train_manifest, role,
        overlap=float(training.get("overlap", 0.25)),
        neg_fraction=float(training.get("neg_fraction", 0.10)),
        small_boost=float(training.get("small_boost", 0.0)),
    )
    sampler = WeightedRandomSampler(
        torch.from_numpy(weights), int(training.get("epoch_samples", 50_000)),
        replacement=True, generator=torch.Generator().manual_seed(seed),
    )
    workers = int(training.get("num_workers", 8))
    train_loader = DataLoader(
        train_dataset, batch_size=int(training.get("batch_size", 4)), sampler=sampler,
        num_workers=workers, pin_memory=True, drop_last=True,
        persistent_workers=workers > 0, worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        calibration_dataset, batch_size=int(training.get("val_batch_size", 4)),
        shuffle=False, num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0, worker_init_fn=seed_worker,
    )

    model = build_expert(encoder_weights=None, deep_supervision=True)
    initial_path = run_root / "init" / "expert.pth"
    initial = torch.load(initial_path, map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(initial["model"], strict=True)
    device, amp_dtype = device_and_amp()
    model = model.to(device)
    channels_last = bool(training.get("channels_last", True))
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema_decay = float(training.get("ema_decay", 0.999))
    ema = ModelEma(model, ema_decay) if ema_decay else None
    optimizer = make_optimizer(
        model,
        encoder_lr=float(training.get("encoder_lr", 3e-6)),
        rest_lr=float(training.get("lr", 1.5e-5)),
        weight_decay=float(training.get("weight_decay", 1e-2)),
        device=device,
    )
    accumulation = int(training.get("grad_accumulation", 3))
    epochs = int(training.get("epochs", 5))
    steps = optimizer_steps(train_loader, accumulation) * epochs
    scheduler = cosine_scheduler_with_warmup(
        optimizer, steps, round(steps * float(training.get("warmup_ratio", 0.03))),
        kind=training.get("lr_schedule", "cosine"),
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda" and amp_dtype == torch.float16)
    loss_cfg = {**expert_cfg["loss"], **training.get("loss", {})}
    criterion = SegmentationLoss(
        bce_weight=float(loss_cfg.get("bce_weight", 1.0)),
        dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
        cls_weight=float(loss_cfg.get("cls_weight", 0.5)),
        lovasz_weight=float(loss_cfg.get("lovasz_weight", 0.5)),
        aux_weight=float(loss_cfg.get("aux_weight", 0.25)),
        edge_weight=float(loss_cfg.get("edge_weight", 0.2)),
        positive_only_mask_loss=True,
        negative_area_weight=float(loss_cfg.get("negative_area_weight", 0.1)),
        negative_area_target=float(loss_cfg.get("negative_area_target", 0.005)),
        boundary_radius=int(loss_cfg.get("boundary_radius", 2)),
    )

    history: list[dict] = []
    start_epoch, best_score = 1, -1.0
    resume = training.get("resume")
    if resume:
        checkpoint = torch.load(Path(resume).expanduser(), map_location="cpu", weights_only=False)
        if checkpoint.get("component") != EXPERT_COMPONENT or checkpoint.get("expert_role") != role:
            raise ValueError("resume checkpoint role/component mismatch")
        model.load_state_dict(checkpoint["model"])
        if ema is not None:
            ema.module.load_state_dict(checkpoint.get("ema") or checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint.get("history", [])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = max((float(row["routed_aic"]) for row in history), default=-1.0)

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 3)
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    route_value = 1 if role == "small" else 0
    routed = calibration_manifest["predicted_route"].to_numpy(np.int64) == route_value
    if not routed.any():
        print(
            f"warning: scout routed no calibration images to {role}; "
            "using the full calibration split for checkpoint selection",
            flush=True,
        )
        routed = np.ones(len(calibration_manifest), dtype=bool)
    for epoch in range(start_epoch, epochs + 1):
        started = time.time()
        losses = train_expert_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device=device, amp_dtype=amp_dtype, accumulation=accumulation,
            channels_last=channels_last, grad_clip=float(training.get("grad_clip", 1.0)),
            ema=ema, log_every=int(training.get("log_every", 20)),
        )
        evaluation_model = ema.module if ema is not None else model
        stats = collect_val_stats(
            evaluation_model, val_loader, device, thresholds, amp_dtype,
            kind=calibration_index["kind"].to_numpy(), channels_last=channels_last,
            show_progress=True,
        )
        full = tune_thresholds(stats)
        full.update(_validation_slices(stats, full, calibration_index))
        route_best = tune_thresholds(_subset_stats(stats, routed))
        record = {
            "epoch": epoch, **losses,
            "aic": full["aic"], "dice_pos": full["dice_pos"], "fpr_neg": full["fpr_neg"],
            "routed_aic": route_best["aic"], "routed_dice_pos": route_best["dice_pos"],
            "routed_fpr_neg": route_best["fpr_neg"],
            "routed_threshold": route_best["threshold"],
            "routed_cls_threshold": route_best["cls_threshold"],
            "routed_min_area": route_best["min_area"],
            "seconds": round(time.time() - started, 1),
        }
        record.update({key: value for key, value in full.items()
                       if key.startswith("dice_area/") or key.startswith("count_area/")
                       or key.startswith("diagnostics/")})
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        state = {
            "architecture_version": ARCHITECTURE_VERSION,
            "component": EXPERT_COMPONENT,
            "expert_role": role,
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.module.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "best": route_best,
            "model_config": {
                "size": EXPERT_SIZE,
                "decoder_channels": list(EXPERT_DECODER_CHANNELS),
                "classifier_mode": "encoder",
            },
        }
        torch.save(state, out / "last.pth")
        if float(route_best["aic"]) > best_score:
            best_score = float(route_best["aic"])
            torch.save(state, out / "best.pth")
            (out / "best.json").write_text(json.dumps(route_best, indent=2), encoding="utf-8")
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return out / "best.pth"
