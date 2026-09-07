"""Frozen post-processing policy shared by calibration, holdout and test."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

POLICY_VERSION = 2


@dataclass(frozen=True)
class DeploymentPolicy:
    pixel_threshold: float = 0.5
    cls_threshold: float = 0.5
    min_area: float = 0.0
    version: int = POLICY_VERSION

    def validate(self) -> None:
        if self.version != POLICY_VERSION:
            raise ValueError(f"unsupported deployment policy version {self.version}")
        for name in ("pixel_threshold", "cls_threshold", "min_area"):
            value = float(getattr(self, name))
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    def save(self, path: str | Path, *, metadata: dict | None = None) -> None:
        self.validate()
        Path(path).write_text(
            json.dumps({"policy": asdict(self), "metadata": metadata or {}},
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "DeploymentPolicy":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        policy = cls(**payload.get("policy", payload))
        policy.validate()
        return policy

    @classmethod
    def from_validation(cls, best: dict) -> "DeploymentPolicy":
        return cls(
            pixel_threshold=float(best["threshold"]),
            cls_threshold=float(best["cls_threshold"]),
            min_area=float(best["min_area"]),
        )


def postprocess_probability(
    probability: np.ndarray,
    classification_probability: float,
    height: int,
    width: int,
    policy: DeploymentPolicy,
) -> np.ndarray:
    """Apply exactly the calibrated hard-MoE submission post-processing."""
    policy.validate()
    full = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = full >= policy.pixel_threshold
    if classification_probability < policy.cls_threshold or mask.mean() < policy.min_area:
        mask.fill(False)
    return mask
