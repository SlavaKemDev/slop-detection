"""Train the EfficientNet-B3 segmentation scout and proxy route heads."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from aic.data import DatasetConfig, ManipulationDataset, encoder_preprocessing, make_balanced_sampler
from aic.engine import collect_val_stats, cosine_scheduler_with_warmup, seed_worker, set_seed, tune_thresholds
from aic.losses import SegmentationLoss
from aic.model import ModelEma
from aic.train import _validation_slices
from . import ARCHITECTURE_VERSION, SCOUT_COMPONENT
from .common import load_splits, save_splits
from .losses import ScoutLoss
from .model import build_scout
from .training import device_and_amp, make_optimizer, optimizer_steps, train_scout_epoch


def _scout_model_config(config: dict) -> dict:
    model = config["scout"]["model"]
    return {
        "encoder": model.get("encoder", "timm-efficientnet-b3"),
        "encoder_weights": model.get("encoder_weights", "imagenet"),
        "decoder_channels": tuple(model.get("decoder_channels", (32, 16, 8, 8, 8))),
        "selector_hidden": tuple(model.get("selector_hidden", (128, 64))),
        "area_classes": int(model.get("area_classes", 4)),
        "use_forensic_stem": bool(model.get("use_forensic_stem", True)),
        "forensic_activation": model.get("forensic_activation", "abs"),
        "deep_supervision": bool(model.get("deep_supervision", True)),
    }


def run(config: dict) -> Path:
    run_root = Path(config["paths"]["run_root"]).expanduser().resolve()
    out = run_root / "scout"
    out.mkdir(parents=True, exist_ok=True)
    seed = int(config["data"].get("seed", 42))
    set_seed(seed)
    torch.multiprocessing.set_sharing_strategy("file_system")
    _, splits, image_source, mask_source = load_splits(config)
    train_index, calibration_index, holdout_index = splits
    save_splits(run_root, *splits)

    scout, training = config["scout"], config["scout"]["training"]
    limit_train, limit_val = training.get("limit_train"), training.get("limit_val")
    if limit_train:
        train_index = train_index.sample(min(int(limit_train), len(train_index)), random_state=seed).reset_index(drop=True)
    if limit_val:
        calibration_index = calibration_index.sample(min(int(limit_val), len(calibration_index)), random_state=seed).reset_index(drop=True)
    model_config = _scout_model_config(config)
    size = int(scout.get("size", 320))
    preprocessing = encoder_preprocessing(model_config["encoder"])
    train_dataset = ManipulationDataset(
        train_index, image_source, mask_source,
        DatasetConfig(
            size=size, forensic_size=size, train=True,
            augmentation_size=int(scout.get("augmentation_size", 1024)),
            aug_preset=scout.get("aug_preset", "mild_freq"), seed=seed,
            interpolation=preprocessing["interpolation"],
            soft_mask=bool(scout.get("soft_mask", True)),
        ),
    )
    calibration_dataset = ManipulationDataset(
        calibration_index, image_source, mask_source,
        DatasetConfig(size=size, forensic_size=size, train=False, seed=seed,
                      interpolation=preprocessing["interpolation"]),
    )
    sampler = make_balanced_sampler(
        train_index, float(training.get("neg_fraction", 0.20)), seed,
        int(training.get("epoch_samples", 50_000)),
        small_boost=float(training.get("small_boost", 0.5)),
    )
    workers = int(training.get("num_workers", 8))
    train_loader = DataLoader(
        train_dataset, batch_size=int(training.get("batch_size", 16)), sampler=sampler,
        num_workers=workers, pin_memory=True, drop_last=True,
        persistent_workers=workers > 0, worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        calibration_dataset, batch_size=int(training.get("val_batch_size", 16)), shuffle=False,
        num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
    )

    resume = training.get("resume")
    if resume:
        model_config["encoder_weights"] = None
    model = build_scout(**model_config)
    device, amp_dtype = device_and_amp()
    model = model.to(device)
    channels_last = bool(training.get("channels_last", True))
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema_decay = float(training.get("ema_decay", 0.999))
    ema = ModelEma(model, ema_decay) if ema_decay else None
    optimizer = make_optimizer(
        model,
        encoder_lr=float(training.get("encoder_lr", 3e-5)),
        rest_lr=float(training.get("lr", 3e-4)),
        weight_decay=float(training.get("weight_decay", 1e-2)),
        device=device,
    )
    accumulation = int(training.get("grad_accumulation", 1))
    epochs = int(training.get("epochs", 12))
    steps = optimizer_steps(train_loader, accumulation) * epochs
    scheduler = cosine_scheduler_with_warmup(
        optimizer, steps, round(steps * float(training.get("warmup_ratio", 0.05))),
        kind=training.get("lr_schedule", "cosine"),
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda" and amp_dtype == torch.float16)
    base_loss = SegmentationLoss(
        bce_weight=1.0, dice_weight=1.0, cls_weight=0.0,
        lovasz_weight=0.5, aux_weight=0.25, edge_weight=0.2,
        positive_only_mask_loss=True, negative_area_weight=0.1,
        negative_area_target=0.005, boundary_radius=2,
    )
    criterion = ScoutLoss(
        base_loss,
        fake_weight=float(scout["loss"].get("fake_weight", 0.5)),
        area_weight=float(scout["loss"].get("area_weight", 0.2)),
        confidence_weight=float(scout["loss"].get("confidence_weight", 0.1)),
        route_weight=float(scout["loss"].get("route_weight", 0.5)),
        route_area=float(scout["loss"].get("route_area", 0.03)),
    )

    history: list[dict] = []
    start_epoch, best_aic = 1, -1.0
    if resume:
        checkpoint = torch.load(Path(resume).expanduser(), map_location="cpu", weights_only=False)
        if checkpoint.get("component") != SCOUT_COMPONENT:
            raise ValueError("resume checkpoint is not a v7 scout")
        model.load_state_dict(checkpoint["model"])
        if ema is not None:
            ema.module.load_state_dict(checkpoint.get("ema") or checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint.get("history", [])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_aic = max((float(row["aic"]) for row in history), default=-1.0)

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 3)
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    for epoch in range(start_epoch, epochs + 1):
        started = time.time()
        losses = train_scout_epoch(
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
        best = tune_thresholds(stats)
        best.update(_validation_slices(stats, best, calibration_index))
        record = {"epoch": epoch, **losses, **best, "seconds": round(time.time() - started, 1)}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        state = {
            "architecture_version": ARCHITECTURE_VERSION,
            "component": SCOUT_COMPONENT,
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.module.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "model_config": {**model_config, "encoder_weights": None},
            "size": size,
            "best": best,
        }
        torch.save(state, out / "last.pth")
        if float(best["aic"]) > best_aic:
            best_aic = float(best["aic"])
            torch.save(state, out / "best.pth")
            (out / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return out / "best.pth"
