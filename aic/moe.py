"""Image-level hard-routed mixture of two segmentation experts.

The router always runs first.  It can early-exit with an empty mask or send the
whole image to exactly one expert.  Both expert routes are budgeted separately;
averaging FLOPs over easy/clean images is explicitly forbidden by the contract.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import build_model

ROUTE_CLEAN = 0
ROUTE_SUBTLE = 1
ROUTE_OBVIOUS = 2
ROUTE_NAMES = ("clean", "subtle", "obvious")

COMPETITION_LIMIT_GFLOPS = 100.0
DEPLOYMENT_CEILING_GFLOPS = 98.0
EXPERT_SIZE = 576
ROUTER_SIZE = 352
EXPERT_DECODER_CHANNELS = (64, 32, 16, 8, 8)


class RouterBlock(nn.Module):
    """Small ConvNeXt-style block; most compute is in efficient 1x1 layers."""

    def __init__(self, channels: int, expansion: int = 4):
        super().__init__()
        hidden = channels * expansion
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=7, padding=3, groups=channels, bias=False
        )
        self.norm = nn.BatchNorm2d(channels)
        self.expand = nn.Conv2d(channels, hidden, kernel_size=1)
        self.project = nn.Conv2d(hidden, channels, kernel_size=1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.expand(x)
        x = F.gelu(x)
        x = self.project(x)
        return residual + self.scale * x


class ImageRouter(nn.Module):
    """Three-way router: clean early exit, subtle expert, obvious expert."""

    def __init__(
        self,
        input_size: int = ROUTER_SIZE,
        widths: tuple[int, ...] = (64, 128, 256, 384),
        depths: tuple[int, ...] = (2, 2, 3, 3),
    ):
        super().__init__()
        if len(widths) != len(depths):
            raise ValueError("router widths and depths must have equal length")
        if input_size <= 0:
            raise ValueError("router input_size must be positive")
        self.input_size = input_size
        self.register_buffer(
            "input_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "input_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        )
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(widths[0]),
        )
        stages: list[nn.Module] = []
        for index, (width, depth) in enumerate(zip(widths, depths)):
            if index:
                stages.append(nn.Sequential(
                    nn.BatchNorm2d(widths[index - 1]),
                    nn.Conv2d(widths[index - 1], width, kernel_size=2, stride=2,
                              bias=False),
                ))
            stages.append(nn.Sequential(*(RouterBlock(width) for _ in range(depth))))
        self.stages = nn.Sequential(*stages)
        self.head_norm = nn.LayerNorm(widths[-1])
        self.head = nn.Linear(widths[-1], len(ROUTE_NAMES))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[-2:] != (self.input_size, self.input_size):
            image = F.interpolate(
                image, size=(self.input_size, self.input_size), mode="bilinear",
                align_corners=False,
            )
        image = (image - self.input_mean) / self.input_std
        features = self.stages(self.stem(image)).mean(dim=(-2, -1))
        return self.head(self.head_norm(features))


def routing_targets(
    labels: torch.Tensor,
    area_fraction: torch.Tensor,
    subtle_threshold: float = 0.08,
) -> torch.Tensor:
    """Convert competition labels and GT area into clean/subtle/obvious targets."""
    if not 0 < subtle_threshold < 1:
        raise ValueError("subtle_threshold must be between zero and one")
    labels = labels.flatten()
    areas = area_fraction.flatten()
    targets = torch.full_like(labels, ROUTE_CLEAN, dtype=torch.long)
    positive = labels >= 0.5
    targets[positive & (areas < subtle_threshold)] = ROUTE_SUBTLE
    targets[positive & (areas >= subtle_threshold)] = ROUTE_OBVIOUS
    return targets


def build_expert(*, encoder_weights: str | None = "imagenet", deep_supervision: bool = True):
    """Build one v5-derived expert sized to leave room for the router."""
    return build_model(
        architecture="combined",
        encoder="tu-maxvit_tiny_tf_512.in1k",
        decoder="unet",
        encoder_weights=encoder_weights,
        use_forensic_stem=True,
        decoder_channels=EXPERT_DECODER_CHANNELS,
        decoder_attention=None,
        deep_supervision=deep_supervision,
        img_size=EXPERT_SIZE,
        forensic_activation="abs",
        classifier_mode="encoder",
        forensic_input_size=EXPERT_SIZE,
        image_classifier=False,
    )


@dataclass(frozen=True)
class RoutingDecision:
    route: torch.Tensor
    probability: torch.Tensor


def decide_routes(
    router_logits: torch.Tensor,
    *,
    fake_threshold: float = 0.5,
    obvious_threshold: float = 0.5,
) -> RoutingDecision:
    """Turn calibrated three-class logits into an early exit or expert route."""
    probability = torch.softmax(router_logits, dim=1)
    fake_probability = probability[:, ROUTE_SUBTLE:].sum(dim=1)
    positive_probability = probability[:, ROUTE_SUBTLE:].clamp_min(1e-8)
    obvious_probability = positive_probability[:, 1] / positive_probability.sum(dim=1)
    route = torch.full(
        (router_logits.shape[0],), ROUTE_CLEAN,
        device=router_logits.device, dtype=torch.long,
    )
    fake = fake_probability >= fake_threshold
    route[fake & (obvious_probability < obvious_threshold)] = ROUTE_SUBTLE
    route[fake & (obvious_probability >= obvious_threshold)] = ROUTE_OBVIOUS
    return RoutingDecision(route=route, probability=probability)


class HardRoutedMoE(nn.Module):
    """Router plus two independently trained experts.

    Route 0 is an actual early exit.  Routes 1 and 2 execute only the selected
    expert.  ``forced_route`` exists solely for deterministic FLOPs/latency
    validation and must not be used for submission prediction.
    """

    def __init__(
        self,
        router: ImageRouter,
        subtle_expert: nn.Module,
        obvious_expert: nn.Module,
        *,
        fake_threshold: float = 0.5,
        obvious_threshold: float = 0.5,
        subtle_mask_threshold: float = 0.5,
        obvious_mask_threshold: float = 0.5,
        clean_logit: float = -20.0,
    ):
        super().__init__()
        for name, value in (("fake_threshold", fake_threshold),
                            ("obvious_threshold", obvious_threshold),
                            ("subtle_mask_threshold", subtle_mask_threshold),
                            ("obvious_mask_threshold", obvious_mask_threshold)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        self.router = router
        self.subtle_expert = subtle_expert
        self.obvious_expert = obvious_expert
        self.fake_threshold = fake_threshold
        self.obvious_threshold = obvious_threshold
        self.subtle_mask_threshold = subtle_mask_threshold
        self.obvious_mask_threshold = obvious_mask_threshold
        self.clean_logit = clean_logit

    def decide(self, router_logits: torch.Tensor) -> RoutingDecision:
        return decide_routes(
            router_logits,
            fake_threshold=self.fake_threshold,
            obvious_threshold=self.obvious_threshold,
        )

    @staticmethod
    def _expert_mask(output) -> torch.Tensor:
        return output[0] if isinstance(output, (tuple, list)) else output

    def forward(
        self,
        image: torch.Tensor,
        forensic_image: torch.Tensor | None = None,
        *,
        forced_route: int | None = None,
        return_route: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        router_logits = self.router(image)
        decision = self.decide(router_logits)
        if forced_route is not None:
            if forced_route not in (ROUTE_CLEAN, ROUTE_SUBTLE, ROUTE_OBVIOUS):
                raise ValueError(f"invalid forced route: {forced_route}")
            route = torch.full_like(decision.route, forced_route)
        else:
            route = decision.route

        mask_logits = image.new_full(
            (image.shape[0], 1, image.shape[-2], image.shape[-1]), self.clean_logit
        )
        forensic = image if forensic_image is None else forensic_image
        for route_id, expert in (
            (ROUTE_SUBTLE, self.subtle_expert),
            (ROUTE_OBVIOUS, self.obvious_expert),
        ):
            indices = torch.nonzero(route == route_id, as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            output = expert(
                image.index_select(0, indices),
                forensic_image=forensic.index_select(0, indices),
            )
            selected_logits = self._expert_mask(output)
            calibrated_threshold = (
                self.subtle_mask_threshold if route_id == ROUTE_SUBTLE
                else self.obvious_mask_threshold
            )
            if calibrated_threshold not in (0.0, 0.5, 1.0):
                selected_logits = selected_logits - math.log(
                    calibrated_threshold / (1.0 - calibrated_threshold)
                )
            mask_logits.index_copy_(0, indices, selected_logits)

        # Exact log-odds of P(fake) versus P(clean), compatible with the
        # validation code's sigmoid-based classifier interface.
        fake_logit = (
            torch.logsumexp(router_logits[:, ROUTE_SUBTLE:], dim=1)
            - router_logits[:, ROUTE_CLEAN]
        ).unsqueeze(1)
        if return_route:
            return mask_logits, fake_logit, route
        return mask_logits, fake_logit


def checkpoint_state(checkpoint: Mapping[str, object]) -> Mapping[str, torch.Tensor]:
    """Prefer EMA while accepting the repository's supported checkpoint shapes."""
    for key in ("ema", "model", "state_dict"):
        state = checkpoint.get(key)
        if isinstance(state, Mapping):
            return state  # type: ignore[return-value]
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint  # type: ignore[return-value]
    raise ValueError("checkpoint contains no model/EMA state_dict")
