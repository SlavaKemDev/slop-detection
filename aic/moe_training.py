"""Schedules and losses for dense-to-sparse MoE training."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .moe import DenseMoEOutput


@dataclass(frozen=True)
class RoutingScheduleConfig:
    temperature_start: float = 2.0
    temperature_end: float = 0.25
    temperature_start_fraction: float = 0.30
    temperature_end_fraction: float = 0.95
    balance_weight: float = 0.05
    balance_start_fraction: float = 0.10
    balance_end_fraction: float = 0.40
    sharpness_weight: float = 0.03
    sharpness_start_fraction: float = 0.35
    sharpness_end_fraction: float = 0.85
    hard_start_fraction: float = 0.70
    hard_end_fraction: float = 0.95

    def validate(self) -> None:
        if self.temperature_start <= 0 or self.temperature_end <= 0:
            raise ValueError("routing temperatures must be positive")
        if self.temperature_end > self.temperature_start:
            raise ValueError("temperature must not rise during hardening")
        if self.balance_weight < 0 or self.sharpness_weight < 0:
            raise ValueError("routing loss weights must be non-negative")
        for name in (
            "temperature", "balance", "sharpness", "hard",
        ):
            start = getattr(self, f"{name}_start_fraction")
            end = getattr(self, f"{name}_end_fraction")
            if not 0 <= start < end <= 1:
                raise ValueError(f"{name} schedule must satisfy 0 <= start < end <= 1")


@dataclass(frozen=True)
class RoutingSchedule:
    temperature: float
    balance_weight: float
    sharpness_weight: float
    hard_mix: float


def _smooth_ramp(progress: float, start: float, end: float) -> float:
    value = min(1.0, max(0.0, (progress - start) / (end - start)))
    return value * value * (3.0 - 2.0 * value)


def schedule_at(progress: float, config: RoutingScheduleConfig) -> RoutingSchedule:
    """Return a continuous schedule for normalized optimizer progress in [0, 1]."""
    config.validate()
    progress = min(1.0, max(0.0, float(progress)))
    temperature_progress = _smooth_ramp(
        progress, config.temperature_start_fraction, config.temperature_end_fraction
    )
    # Geometric interpolation changes the softmax scale smoothly in log space.
    temperature = config.temperature_start * (
        config.temperature_end / config.temperature_start
    ) ** temperature_progress
    return RoutingSchedule(
        temperature=temperature,
        balance_weight=config.balance_weight * _smooth_ramp(
            progress, config.balance_start_fraction, config.balance_end_fraction
        ),
        sharpness_weight=config.sharpness_weight * _smooth_ramp(
            progress, config.sharpness_start_fraction, config.sharpness_end_fraction
        ),
        hard_mix=_smooth_ramp(
            progress, config.hard_start_fraction, config.hard_end_fraction
        ),
    )


def routing_regularizers(probability: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-image uncertainty and batch-level expert-death penalties.

    Both terms are normalized to [0, 1]. Minimizing ``sharpness`` makes each
    sample choose one expert; minimizing ``balance`` keeps aggregate usage from
    collapsing to one expert.
    """
    if probability.ndim != 2 or probability.shape[1] < 2:
        raise ValueError("router probability must have shape [batch, experts>=2]")
    normalizer = math.log(probability.shape[1])
    log_probability = probability.clamp_min(1e-8).log()
    sharpness = -(probability * log_probability).sum(dim=1).mean() / normalizer
    balance = expert_death_penalty(probability.mean(dim=0))
    return sharpness, balance


def expert_death_penalty(mean_probability: torch.Tensor) -> torch.Tensor:
    """Normalized entropy deficit of an aggregate expert-usage distribution."""
    if mean_probability.ndim != 1 or mean_probability.numel() < 2:
        raise ValueError("mean_probability must be a vector over experts")
    normalizer = math.log(mean_probability.numel())
    probability = mean_probability / mean_probability.sum().clamp_min(1e-8)
    return 1.0 + (
        probability * probability.clamp_min(1e-8).log()
    ).sum() / normalizer


def moe_loss(
    output: DenseMoEOutput,
    base_criterion,
    mask_target: torch.Tensor,
    label_target: torch.Tensor,
    schedule: RoutingSchedule,
    balance_probability: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Apply the unchanged v5 objective to the mixture, then route regularizers."""
    base_loss, parts = base_criterion(
        output.mask_logits,
        output.cls_logits,
        mask_target,
        label_target,
        output.aux_logits,
        output.edge_logits,
    )
    uncertainty, _ = routing_regularizers(output.probabilities)
    if balance_probability is None:
        balance_probability = output.probabilities.mean(dim=0)
    elif balance_probability.ndim == 2:
        balance_probability = balance_probability.mean(dim=0)
    expert_death = expert_death_penalty(balance_probability)
    total = (
        base_loss
        + schedule.sharpness_weight * uncertainty
        + schedule.balance_weight * expert_death
    )
    route = output.probabilities.argmax(dim=1)
    metrics = {
        **parts,
        "v5_loss": float(base_loss.detach()),
        "route_uncertainty": float(uncertainty.detach()),
        "expert_death": float(expert_death.detach()),
        "route_max_probability": float(output.probabilities.max(dim=1).values.mean().detach()),
        "temperature": schedule.temperature,
        "sharpness_weight": schedule.sharpness_weight,
        "balance_weight": schedule.balance_weight,
        "hard_mix": schedule.hard_mix,
        "total": float(total.detach()),
    }
    for index in range(output.probabilities.shape[1]):
        metrics[f"probability_expert_{index}"] = float(
            output.probabilities[:, index].mean().detach()
        )
        metrics[f"top1_expert_{index}"] = float((route == index).float().mean().detach())
    return total, metrics
