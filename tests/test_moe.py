from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import torch

from aic.finetune_moe import _hard_route_loss, _route_balanced_sampler
from aic.losses import SegmentationLoss
from aic.moe import ImageRouter, SoftToHardMoE
from aic.moe_training import (RoutingScheduleConfig, routing_regularizers,
                              schedule_at)


class FixedRouter(torch.nn.Module):
    num_experts = 3

    def __init__(self, logits=(0.0, 0.0, 0.0)):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor(logits, dtype=torch.float32))

    def forward(self, image):
        return self.logits.unsqueeze(0).expand(image.shape[0], -1)


class CountingExpert(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(value))
        self.calls = 0

    def forward(self, image, forensic_image=None):
        assert forensic_image is not None
        self.calls += 1
        mask = self.value * torch.ones(
            image.shape[0], 1, *image.shape[-2:], device=image.device
        )
        cls = self.value.expand(image.shape[0], 1)
        return mask, cls


def test_dense_training_is_probability_weighted():
    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(4.0)]
    model = SoftToHardMoE(FixedRouter(), experts)
    image = torch.rand(2, 3, 8, 8)
    output = model.forward_dense(image, forensic_image=image)
    assert all(expert.calls == 1 for expert in experts)
    assert torch.allclose(output.probabilities, torch.full((2, 3), 1 / 3))
    assert torch.allclose(output.mask_logits, torch.full((2, 1, 8, 8), 7 / 3))
    output.mask_logits.mean().backward()
    assert all(expert.value.grad is not None for expert in experts)
    assert model.router.logits.grad is not None


def test_deployment_runs_only_top1_expert():
    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(4.0)]
    model = SoftToHardMoE(FixedRouter((0.0, 3.0, 1.0)), experts)
    image = torch.rand(2, 3, 8, 8)
    masks, classes, routes = model(
        image, forensic_image=image, return_route=True
    )
    assert routes.tolist() == [1, 1]
    assert [expert.calls for expert in experts] == [0, 1, 0]
    assert torch.all(masks == 2.0)
    assert torch.all(classes == 2.0)


def test_inactive_expert_is_never_selected():
    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(4.0)]
    model = SoftToHardMoE(FixedRouter((0.0, 9.0, 1.0)), experts)
    model.set_active_experts([0, 2])
    image = torch.rand(3, 3, 8, 8)
    masks, _, routes = model(image, forensic_image=image, return_route=True)
    assert routes.tolist() == [2, 2, 2]
    assert [expert.calls for expert in experts] == [0, 0, 1]
    assert torch.all(masks == 4.0)
    probability = torch.softmax(model.route_logits(image), dim=1)
    assert torch.all(probability[:, 1] == 0)


def test_inactive_expert_is_masked_for_dense_and_sparse_routing():
    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(4.0)]
    model = SoftToHardMoE(FixedRouter((0.0, 9.0, 2.0)), experts)
    model.set_active_experts((0, 2))
    image = torch.rand(2, 3, 8, 8)
    dense = model.forward_dense(image, forensic_image=image, hard_mix=1.0)
    assert dense.probabilities[:, 1].eq(0).all()
    assert dense.mixture_weights.detach().tolist() == [[0.0, 0.0, 1.0]] * 2
    masks, _, routes = model(image, forensic_image=image, return_route=True)
    assert routes.tolist() == [2, 2]
    assert torch.all(masks == 4.0)


def test_hard_finetune_updates_only_experts_selected_by_cached_routes():
    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(4.0)]
    model = SoftToHardMoE(FixedRouter(), experts)
    model.set_active_experts([0, 2])
    image = torch.rand(2, 3, 8, 8)
    loss, _, routes = _hard_route_loss(
        model, image, image, torch.ones(2, 1, 8, 8), torch.ones(2),
        SegmentationLoss(aux_weight=0, edge_weight=0), "balanced",
        torch.tensor([0, 2]),
    )
    loss.backward()
    assert routes.tolist() == [0, 2]
    assert experts[0].value.grad is not None
    assert experts[1].value.grad is None
    assert experts[2].value.grad is not None
    assert model.router.logits.grad is None


def test_route_sampler_balances_routes_and_negatives_inside_each_route():
    table = pd.DataFrame({
        "label": [1, 1, 1, 0, 1, 0],
        "area_frac": [0.2, 0.2, 0.2, 0.0, 0.2, 0.0],
    })
    routes = torch.tensor([0, 0, 0, 0, 2, 2])
    args = SimpleNamespace(
        active_experts=[0, 2], neg_fraction=0.1, small_boost=0.0,
        seed=42, epoch_samples=100,
    )
    weights = _route_balanced_sampler(table, routes, args).weights.numpy()
    for expert_index in (0, 2):
        selected = routes.numpy() == expert_index
        assert abs(weights[selected].sum() - 0.5) < 1e-9
        negative = selected & (table["label"].to_numpy() == 0)
        assert abs(weights[negative].sum() - 0.05) < 1e-9


def test_deployment_buffers_follow_autocast_expert_dtype():
    class BFloat16Expert(CountingExpert):
        def forward(self, image, forensic_image=None):
            mask, cls = super().forward(image, forensic_image)
            return mask.to(torch.bfloat16), cls.to(torch.bfloat16)

    experts = [BFloat16Expert(1.0), BFloat16Expert(2.0), BFloat16Expert(4.0)]
    model = SoftToHardMoE(FixedRouter((0.0, 3.0, 1.0)), experts)
    masks, classes = model(torch.rand(2, 3, 8, 8))
    assert masks.dtype == torch.bfloat16
    assert classes.dtype == torch.bfloat16
    assert torch.all(masks == 2.0)


def test_straight_through_final_mix_is_one_hot_but_router_has_gradient():
    router = FixedRouter((0.0, 2.0, 1.0))
    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(4.0)]
    output = SoftToHardMoE(router, experts).forward_dense(
        torch.rand(1, 3, 4, 4), forensic_image=torch.rand(1, 3, 4, 4),
        hard_mix=1.0,
    )
    assert output.mixture_weights.detach().tolist() == [[0.0, 1.0, 0.0]]
    output.mask_logits.mean().backward()
    assert router.logits.grad is not None and router.logits.grad.abs().sum() > 0


def test_regularizers_have_opposite_correct_extrema():
    uniform = torch.full((12, 3), 1 / 3)
    diverse_hard = torch.eye(3).repeat(4, 1)
    collapsed = torch.tensor([[1.0, 0.0, 0.0]]).repeat(12, 1)
    uniform_uncertainty, uniform_death = routing_regularizers(uniform)
    hard_uncertainty, diverse_death = routing_regularizers(diverse_hard)
    _, collapsed_death = routing_regularizers(collapsed)
    assert torch.isclose(uniform_uncertainty, torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(uniform_death, torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(hard_uncertainty, torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(diverse_death, torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(collapsed_death, torch.tensor(1.0), atol=1e-6)


def test_schedule_starts_soft_and_finishes_hard():
    config = RoutingScheduleConfig()
    start, finish = schedule_at(0.0, config), schedule_at(1.0, config)
    assert start.temperature == config.temperature_start
    assert start.balance_weight == start.sharpness_weight == start.hard_mix == 0.0
    assert finish.temperature == config.temperature_end
    assert finish.balance_weight == config.balance_weight
    assert finish.sharpness_weight == config.sharpness_weight
    assert finish.hard_mix == 1.0


def test_router_keeps_three_latent_classes():
    router = ImageRouter(input_size=32, widths=(8, 16), depths=(1, 1))
    assert router(torch.rand(2, 3, 32, 32)).shape == (2, 3)
