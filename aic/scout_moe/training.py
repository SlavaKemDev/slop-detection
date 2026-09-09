"""Small, shared training loops with real gradient accumulation."""

from __future__ import annotations

import math
import time

import torch

from aic.engine import tqdm
from .losses import ScoutLoss


def device_and_amp() -> tuple[str, torch.dtype]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    return device, torch.bfloat16 if bf16 else torch.float16


def make_optimizer(
    model: torch.nn.Module, *, encoder_lr: float, rest_lr: float,
    weight_decay: float, device: str,
) -> torch.optim.Optimizer:
    encoder, rest = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (encoder if "net.encoder" in name else rest).append(parameter)
    groups = [
        {"name": "encoder", "params": encoder, "lr": encoder_lr},
        {"name": "rest", "params": rest, "lr": rest_lr},
    ]
    kwargs = {"lr": rest_lr, "weight_decay": weight_decay}
    if device == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(groups, **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(groups, **kwargs)


def optimizer_steps(loader, accumulation: int) -> int:
    if accumulation <= 0:
        raise ValueError("grad_accumulation must be positive")
    return math.ceil(len(loader) / accumulation)


def _accumulation_divisor(step: int, total: int, accumulation: int) -> int:
    """Keep the final short accumulation window at the same gradient scale."""
    remainder = total % accumulation
    if remainder and step >= total - remainder:
        return remainder
    return accumulation


def _move(batch: dict, device: str, channels_last: bool):
    def one(value):
        value = value.to(device, non_blocking=True)
        return value.to(memory_format=torch.channels_last) if channels_last else value
    image = one(batch["image"])
    forensic = one(batch["forensic_image"]) if "forensic_image" in batch else None
    mask = batch["mask"].to(device, non_blocking=True)
    label = batch["label"].to(device, non_blocking=True)
    return image, forensic, mask, label


def train_scout_epoch(
    model, loader, criterion: ScoutLoss, optimizer, scheduler, scaler,
    *, device: str, amp_dtype: torch.dtype, accumulation: int,
    channels_last: bool, grad_clip: float, ema=None, log_every: int = 20,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running: dict[str, float] = {}
    started = time.time()
    for step, batch in enumerate(tqdm(loader, desc="train scout", leave=False)):
        image, forensic, mask, label = _move(batch, device, channels_last)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            output = model.forward_all(image, forensic)
            loss, parts = criterion(output, mask, label)
            scaled_loss = loss / _accumulation_divisor(step, len(loader), accumulation)
        scaler.scale(scaled_loss).backward()
        update = (step + 1) % accumulation == 0 or step + 1 == len(loader)
        if update:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if ema is not None:
                ema.update(model)
        for key, value in parts.items():
            running[key] = running.get(key, 0.0) + float(value)
        if step and (step + 1) % log_every == 0:
            rate = (step + 1) * image.shape[0] / max(time.time() - started, 1e-6)
            print(f"scout step {step + 1}/{len(loader)} loss={running['total']/(step+1):.4f} {rate:.1f} img/s", flush=True)
    return {key: value / max(len(loader), 1) for key, value in running.items()}


def train_expert_epoch(
    model, loader, criterion, optimizer, scheduler, scaler,
    *, device: str, amp_dtype: torch.dtype, accumulation: int,
    channels_last: bool, grad_clip: float, ema=None, log_every: int = 20,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running: dict[str, float] = {}
    started = time.time()
    for step, batch in enumerate(tqdm(loader, desc="train expert", leave=False)):
        image, forensic, mask, label = _move(batch, device, channels_last)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            output = model(image, forensic_image=forensic)
            loss, parts = criterion(
                output[0], output[1], mask, label,
                output[2] if len(output) > 2 else None,
                output[3] if len(output) > 3 else None,
            )
            scaled_loss = loss / _accumulation_divisor(step, len(loader), accumulation)
        scaler.scale(scaled_loss).backward()
        update = (step + 1) % accumulation == 0 or step + 1 == len(loader)
        if update:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if ema is not None:
                ema.update(model)
        for key, value in parts.items():
            running[key] = running.get(key, 0.0) + float(value)
        if step and (step + 1) % log_every == 0:
            rate = (step + 1) * batch["image"].shape[0] / max(time.time() - started, 1e-6)
            print(f"expert step {step + 1}/{len(loader)} loss={running['total']/(step+1):.4f} {rate:.1f} img/s", flush=True)
    return {key: value / max(len(loader), 1) for key, value in running.items()}
