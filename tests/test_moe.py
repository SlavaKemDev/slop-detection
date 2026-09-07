from __future__ import annotations

import pandas as pd
import torch

from aic.index import filter_expert_training
from aic.moe import (
    ROUTE_CLEAN,
    ROUTE_OBVIOUS,
    ROUTE_SUBTLE,
    HardRoutedMoE,
    routing_targets,
)
from aic.train_router import _loss, _routing_metrics, _sampler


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


def test_routing_targets_have_clean_subtle_and_obvious_classes():
    labels = torch.tensor([0.0, 1.0, 1.0])
    areas = torch.tensor([0.0, 0.079, 0.08])
    assert routing_targets(labels, areas).tolist() == [
        ROUTE_CLEAN, ROUTE_SUBTLE, ROUTE_OBVIOUS,
    ]


def test_clean_route_is_a_real_early_exit():
    subtle, obvious = CountingExpert(1.0), CountingExpert(2.0)
    model = HardRoutedMoE(FixedRouter(ROUTE_CLEAN), subtle, obvious)
    image = torch.rand(2, 3, 8, 8)
    masks, _, routes = model(image, forensic_image=image, return_route=True)
    assert routes.tolist() == [ROUTE_CLEAN, ROUTE_CLEAN]
    assert subtle.calls == obvious.calls == 0
    assert torch.all(masks == model.clean_logit)


def test_only_selected_expert_runs():
    subtle, obvious = CountingExpert(1.0), CountingExpert(2.0)
    image = torch.rand(1, 3, 8, 8)
    model = HardRoutedMoE(FixedRouter(ROUTE_SUBTLE), subtle, obvious)
    masks, _ = model(image, forensic_image=image)
    assert subtle.calls == 1 and obvious.calls == 0
    assert torch.all(masks == 1.0)


def test_expert_training_sets_overlap_around_route_boundary():
    index = pd.DataFrame({
        "label": [0, 1, 1, 1, 1],
        "area_frac": [0.0, 0.02, 0.06, 0.10, 0.20],
        "name": ["negative", "tiny", "overlap-low", "overlap-high", "large"],
    })
    subtle = filter_expert_training(index, "subtle")
    obvious = filter_expert_training(index, "obvious")
    assert subtle["name"].tolist() == ["negative", "tiny", "overlap-low", "overlap-high"]
    assert obvious["name"].tolist() == ["negative", "overlap-low", "overlap-high", "large"]


def test_router_sampler_balances_clean_against_both_fake_routes():
    targets = torch.tensor([0] * 100 + [1] * 20 + [2] * 5)
    sampled = list(_sampler(targets, 40_000, seed=42, clean_fraction=0.5))
    classes = targets[sampled]
    fractions = torch.bincount(classes, minlength=3).float() / len(classes)
    assert torch.allclose(fractions, torch.tensor([0.5, 0.25, 0.25]), atol=0.015)


def test_router_loss_separates_fake_detection_from_expert_choice():
    targets = torch.tensor([0, 1, 2])
    labels = torch.tensor([0.0, 1.0, 1.0])
    logits = torch.tensor([
        [3.0, -1.0, -1.0],
        [-1.0, 3.0, -1.0],
        [-1.0, -1.0, 3.0],
    ], requires_grad=True)

    loss, parts = _loss(logits, targets, labels, expert_weight=1.0)
    loss.backward()

    assert parts["fake_loss"] < 0.1
    assert parts["expert_loss"] < 0.1
    assert logits.grad is not None


def test_router_threshold_scoring_executes_both_expert_routes():
    probability = torch.tensor([
        [0.90, 0.05, 0.05],
        [0.10, 0.80, 0.10],
        [0.10, 0.10, 0.80],
    ])
    truth = torch.tensor([ROUTE_CLEAN, ROUTE_SUBTLE, ROUTE_OBVIOUS])
    official_negative = torch.tensor([True, False, False])

    metrics, prediction = _routing_metrics(
        probability, truth, official_negative,
        fake_threshold=0.5, obvious_threshold=0.5,
    )

    assert prediction.tolist() == truth.tolist()
    assert metrics["router_score"] == 1.0
    assert metrics["confusion"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
