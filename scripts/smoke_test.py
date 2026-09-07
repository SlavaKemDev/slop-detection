"""Dependency-light smoke suite for environments without pytest installed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import yaml

from aic.index import filter_expert_training
from aic.model import build_model
from aic.moe import (
    ROUTE_CLEAN,
    ROUTE_SUBTLE,
    HardRoutedMoE,
    routing_targets,
)
from aic.moe_flops import measure


class FixedRouter(torch.nn.Module):
    def __init__(self, route: int):
        super().__init__()
        self.route = route

    def forward(self, image):
        logits = image.new_full((image.shape[0], 3), -10.0)
        logits[:, self.route] = 10.0
        return logits


class CountingExpert(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value
        self.calls = 0

    def forward(self, image, forensic_image=None):
        assert forensic_image is not None
        self.calls += 1
        return image.new_full((image.shape[0], 1, *image.shape[-2:]), self.value), None


def main() -> None:
    json.loads((ROOT / "solution.ipynb").read_text(encoding="utf-8"))
    yaml.safe_load((ROOT / "configs/moe_v6.yaml").read_text(encoding="utf-8"))

    targets = routing_targets(
        torch.tensor([0.0, 1.0, 1.0]), torch.tensor([0.0, 0.079, 0.08])
    )
    assert targets.tolist() == [0, 1, 2]
    frame = pd.DataFrame({
        "label": [0, 1, 1, 1, 1],
        "area_frac": [0.0, 0.02, 0.06, 0.10, 0.20],
    })
    assert len(filter_expert_training(frame, "subtle")) == 4
    assert len(filter_expert_training(frame, "obvious")) == 4

    image = torch.rand(2, 3, 8, 8)
    subtle, obvious = CountingExpert(1.0), CountingExpert(2.0)
    moe = HardRoutedMoE(FixedRouter(ROUTE_CLEAN), subtle, obvious)
    masks, _ = moe(image, forensic_image=image)
    assert subtle.calls == obvious.calls == 0 and torch.all(masks == -20)
    subtle, obvious = CountingExpert(1.0), CountingExpert(2.0)
    moe = HardRoutedMoE(FixedRouter(ROUTE_SUBTLE), subtle, obvious)
    masks, _ = moe(image, forensic_image=image)
    assert subtle.calls == 1 and obvious.calls == 0 and torch.all(masks == 1)

    expert = build_model(
        encoder="resnet18", encoder_weights=None,
        decoder_channels=(32, 16, 8, 4, 2), decoder_attention=None,
        deep_supervision=False, use_forensic_stem=False, image_classifier=False,
    )
    mask, classification = expert(torch.rand(2, 3, 32, 32))
    assert mask.shape == (2, 1, 32, 32) and classification is None

    budget = measure("cpu")
    assert budget["passed"], budget["errors"]
    assert budget["minimum_margin_gflops"] >= 2.0
    print(json.dumps(budget, indent=2, ensure_ascii=False))
    print("MoE v6 smoke tests passed")


if __name__ == "__main__":
    main()
