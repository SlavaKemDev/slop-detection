"""Deployment policy and calibration for the hard-routed MoE.

Calibration uses cached counterfactual outputs from both frozen experts.  This
is intentionally dense offline computation; deployed inference remains top-1.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .engine import FPR_AREA_THRESHOLD, ValStats
from .moe import ROUTE_CLEAN, ROUTE_OBVIOUS, ROUTE_SUBTLE


POLICY_VERSION = 1


@dataclass(frozen=True)
class DeploymentPolicy:
    fake_threshold: float = 0.5
    obvious_threshold: float = 0.5
    subtle_pixel_threshold: float = 0.5
    obvious_pixel_threshold: float = 0.5
    subtle_min_area: float = 0.0
    obvious_min_area: float = 0.0
    version: int = POLICY_VERSION

    def validate(self) -> None:
        if self.version != POLICY_VERSION:
            raise ValueError(f"unsupported deployment policy version {self.version}")
        for name, value in asdict(self).items():
            if name == "version":
                continue
            if not 0 <= float(value) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    def save(self, path: str | Path, *, metadata: dict | None = None) -> None:
        self.validate()
        payload = {"policy": asdict(self), "metadata": metadata or {}}
        Path(path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "DeploymentPolicy":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        values = payload.get("policy", payload)
        policy = cls(**values)
        policy.validate()
        return policy


def decide_routes_numpy(probability: np.ndarray, policy: DeploymentPolicy) -> np.ndarray:
    """Apply exactly the deployed two-stage clean/expert decision."""
    policy.validate()
    if probability.ndim != 2 or probability.shape[1] != 3:
        raise ValueError("router probability must have shape [N, 3]")
    fake_probability = probability[:, ROUTE_SUBTLE:].sum(axis=1)
    denominator = np.maximum(fake_probability, 1e-12)
    conditional_obvious = probability[:, ROUTE_OBVIOUS] / denominator
    route = np.full(len(probability), ROUTE_CLEAN, dtype=np.int64)
    fake = fake_probability >= policy.fake_threshold
    route[fake & (conditional_obvious < policy.obvious_threshold)] = ROUTE_SUBTLE
    route[fake & (conditional_obvious >= policy.obvious_threshold)] = ROUTE_OBVIOUS
    return route


def _threshold_index(stats: ValStats, value: float) -> int:
    index = int(np.argmin(np.abs(stats.thresholds - value)))
    if not np.isclose(stats.thresholds[index], value, atol=5e-4):
        raise ValueError(f"pixel threshold {value} is absent from cached grid")
    return index


def score_policy(
    router_probability: np.ndarray,
    subtle: ValStats,
    obvious: ValStats,
    policy: DeploymentPolicy,
) -> dict[str, float | int | dict[str, int]]:
    """Score one policy using actual predicted routes, never GT routing."""
    n = len(router_probability)
    if any(len(value.label) != n for value in (subtle, obvious)):
        raise ValueError("router and expert statistics have different lengths")
    if not np.array_equal(subtle.label, obvious.label):
        raise ValueError("expert statistics use different example order")
    route = decide_routes_numpy(router_probability, policy)
    dice = np.zeros(n, dtype=np.float64)
    area = np.zeros(n, dtype=np.float64)
    for route_id, stats, pixel_threshold, min_area in (
        (ROUTE_SUBTLE, subtle, policy.subtle_pixel_threshold, policy.subtle_min_area),
        (ROUTE_OBVIOUS, obvious, policy.obvious_pixel_threshold, policy.obvious_min_area),
    ):
        selected = route == route_id
        threshold_index = _threshold_index(stats, pixel_threshold)
        route_area = stats.area[:, threshold_index]
        accepted = selected & (route_area >= min_area)
        dice[accepted] = stats.dice[accepted, threshold_index]
        area[accepted] = route_area[accepted]

    positive = subtle.label > 0.5
    official_negative = ~positive
    if subtle.kind is not None:
        official_negative &= subtle.kind == "stage1_neg"
    dice_positive = float(dice[positive].mean()) if positive.any() else 0.0
    fpr_negative = float((area[official_negative] >= FPR_AREA_THRESHOLD).mean()) \
        if official_negative.any() else 0.0
    specificity = 1.0 - fpr_negative
    aic = (2 * dice_positive * specificity / (dice_positive + specificity)
           if dice_positive + specificity > 0 else 0.0)
    route_counts = {
        "clean": int((route == ROUTE_CLEAN).sum()),
        "subtle": int((route == ROUTE_SUBTLE).sum()),
        "obvious": int((route == ROUTE_OBVIOUS).sum()),
    }
    return {
        "aic": aic,
        "dice_pos": dice_positive,
        "fpr_neg": fpr_negative,
        "fake_recall": float((route[positive] != ROUTE_CLEAN).mean()) if positive.any() else 0.0,
        "route_counts": route_counts,
    }


def tune_policy(
    router_probability: np.ndarray,
    subtle: ValStats,
    obvious: ValStats,
    *,
    max_rounds: int = 6,
) -> tuple[DeploymentPolicy, dict[str, float | int | dict[str, int]]]:
    """Coordinate-search the complete deployed policy on calibration only."""
    pixel_values = tuple(float(value) for value in subtle.thresholds)
    if not np.array_equal(subtle.thresholds, obvious.thresholds):
        raise ValueError("expert threshold grids differ")
    candidates = {
        "fake_threshold": tuple(np.round(np.arange(0.05, 0.951, 0.025), 3)),
        "obvious_threshold": tuple(np.round(np.arange(0.05, 0.951, 0.025), 3)),
        "subtle_pixel_threshold": pixel_values,
        "obvious_pixel_threshold": pixel_values,
        "subtle_min_area": (0.0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01),
        "obvious_min_area": (0.0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01),
    }
    starts = (
        DeploymentPolicy(),
        DeploymentPolicy(fake_threshold=0.35),
        DeploymentPolicy(fake_threshold=0.65),
    )
    best_policy = starts[0]
    best_metrics = score_policy(router_probability, subtle, obvious, best_policy)
    for start in starts:
        policy = start
        metrics = score_policy(router_probability, subtle, obvious, policy)
        for _ in range(max_rounds):
            changed = False
            for field, values in candidates.items():
                local_policy, local_metrics = policy, metrics
                for value in values:
                    candidate = replace(policy, **{field: float(value)})
                    candidate_metrics = score_policy(
                        router_probability, subtle, obvious, candidate
                    )
                    if float(candidate_metrics["aic"]) > float(local_metrics["aic"]) + 1e-12:
                        local_policy, local_metrics = candidate, candidate_metrics
                if local_policy != policy:
                    policy, metrics, changed = local_policy, local_metrics, True
            if not changed:
                break
        if float(metrics["aic"]) > float(best_metrics["aic"]):
            best_policy, best_metrics = policy, metrics
    return best_policy, best_metrics


def postprocess_probability(
    probability: np.ndarray,
    route: int,
    height: int,
    width: int,
    policy: DeploymentPolicy,
) -> np.ndarray:
    """Shared native-size postprocessing for holdout and competition test."""
    full = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)
    if route == ROUTE_CLEAN:
        return np.zeros((height, width), dtype=bool)
    if route == ROUTE_SUBTLE:
        mask = full >= policy.subtle_pixel_threshold
        min_area = policy.subtle_min_area
    elif route == ROUTE_OBVIOUS:
        mask = full >= policy.obvious_pixel_threshold
        min_area = policy.obvious_min_area
    else:
        raise ValueError(f"unknown route {route}")
    if mask.mean() < min_area:
        mask.fill(False)
    return mask
