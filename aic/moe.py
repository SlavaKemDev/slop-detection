"""Dense-training, sparse-inference image-level mixture of experts.

Training evaluates every expert and mixes its logits with router probabilities.
The routing distribution is gradually hardened, while deployment computes the
router and exactly one top-1 expert. FLOPs are therefore budgeted per route,
never as the sum of all experts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import build_model

NUM_EXPERTS = 3
EXPERT_NAMES = tuple(f"expert_{index}" for index in range(NUM_EXPERTS))
MOE_ARCHITECTURE_VERSION = 6
MOE_OBJECTIVE_VERSION = 3

# Legacy names remain importable by the generic v5 trainer, but are not used by
# the v6 MoE pipeline. New routes are simply 0..NUM_EXPERTS-1.
ROUTE_CLEAN = -1
ROUTE_SUBTLE = 0
ROUTE_OBVIOUS = 1
ROUTE_NAMES = EXPERT_NAMES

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
    """Predict image-level probabilities over three latent segmentation experts."""

    def __init__(
        self,
        input_size: int = ROUTER_SIZE,
        num_experts: int = NUM_EXPERTS,
        widths: tuple[int, ...] = (64, 128, 256, 384),
        depths: tuple[int, ...] = (2, 2, 3, 3),
    ):
        super().__init__()
        if len(widths) != len(depths):
            raise ValueError("router widths and depths must have equal length")
        if input_size <= 0 or num_experts < 2:
            raise ValueError("router input_size must be positive and num_experts >= 2")
        self.input_size = input_size
        self.num_experts = num_experts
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
        self.head = nn.Linear(widths[-1], num_experts)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[-2:] != (self.input_size, self.input_size):
            image = F.interpolate(
                image, size=(self.input_size, self.input_size), mode="bilinear",
                align_corners=False,
            )
        image = (image - self.input_mean) / self.input_std
        features = self.stages(self.stem(image)).mean(dim=(-2, -1))
        return self.head(self.head_norm(features))


def build_expert(*, encoder_weights: str | None = "imagenet",
                 deep_supervision: bool = True):
    """Build a complete v5-derived expert within the 93-GFLOP route budget.

    Each expert retains the v5 image classifier. The router chooses an expert;
    the selected expert still decides clean/fake in the same way as v5.
    """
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
        image_classifier=True,
    )


@dataclass
class DenseMoEOutput:
    """Outputs required by the v5 loss and the routing regularizers."""

    mask_logits: torch.Tensor
    cls_logits: torch.Tensor
    aux_logits: list[torch.Tensor] | None
    edge_logits: torch.Tensor | None
    router_logits: torch.Tensor
    probabilities: torch.Tensor
    mixture_weights: torch.Tensor


def _weighted_sum(values: Sequence[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
    if len(values) != weights.shape[1]:
        raise ValueError("expert output count does not match router width")
    stacked = torch.stack(tuple(values), dim=1)
    shape = (weights.shape[0], weights.shape[1]) + (1,) * (stacked.ndim - 2)
    return (stacked * weights.reshape(shape)).sum(dim=1)


def _split_expert_output(output) -> tuple[
    torch.Tensor, torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None
]:
    if not isinstance(output, (tuple, list)) or len(output) < 2:
        raise TypeError("a v5 expert must return mask and classification logits")
    mask_logits, cls_logits = output[:2]
    if cls_logits is None:
        raise ValueError("soft-to-hard MoE experts must keep the v5 image classifier")
    aux_logits = output[2] if len(output) > 2 else None
    edge_logits = output[3] if len(output) > 3 else None
    return mask_logits, cls_logits, aux_logits, edge_logits


class SoftToHardMoE(nn.Module):
    """Three dense-training experts with true top-1 sparse deployment."""

    def __init__(self, router: ImageRouter, experts: Sequence[nn.Module]):
        super().__init__()
        if len(experts) != router.num_experts:
            raise ValueError("router width and number of experts must match")
        self.router = router
        self.experts = nn.ModuleList(experts)
        # Runtime policy rather than a persistent buffer: old v6 checkpoints
        # remain strict-load compatible, while a finetuned checkpoint restores
        # the policy from its saved args in ``predict_moe.load_model``.
        self._active_experts = tuple(range(len(experts)))

    @property
    def num_experts(self) -> int:
        return len(self.experts)

    @property
    def active_experts(self) -> tuple[int, ...]:
        return self._active_experts

    def set_active_experts(self, active_experts: Sequence[int] | None) -> None:
        """Restrict top-1 routing without changing the checkpoint state_dict."""
        active = (tuple(range(self.num_experts)) if active_experts is None else
                  tuple(dict.fromkeys(int(index) for index in active_experts)))
        if not active:
            raise ValueError("at least one expert must remain active")
        if any(index < 0 or index >= self.num_experts for index in active):
            raise ValueError(f"invalid active experts: {active}")
        self._active_experts = active

    def route_logits(self, image: torch.Tensor) -> torch.Tensor:
        """Return router logits with inactive experts impossible to select."""
        logits = self.router(image)
        if len(self._active_experts) == self.num_experts:
            return logits
        active = torch.zeros(self.num_experts, dtype=torch.bool, device=logits.device)
        active[list(self._active_experts)] = True
        return logits.masked_fill(~active.unsqueeze(0), torch.finfo(logits.dtype).min)

    def route(self, image: torch.Tensor) -> torch.Tensor:
        return self.route_logits(image).argmax(dim=1)

    def forward_dense(
        self,
        image: torch.Tensor,
        forensic_image: torch.Tensor | None = None,
        *,
        temperature: float = 1.0,
        hard_mix: float = 0.0,
    ) -> DenseMoEOutput:
        """Evaluate every expert and smoothly interpolate soft to ST top-1 mixing."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 <= hard_mix <= 1:
            raise ValueError("hard_mix must be in [0, 1]")
        router_logits = self.route_logits(image)
        probability = torch.softmax(router_logits / temperature, dim=1)
        hard = F.one_hot(
            probability.argmax(dim=1), num_classes=self.num_experts
        ).to(probability.dtype)
        # Straight-through one-hot: hard in forward, soft router gradient.
        straight_through = hard - probability.detach() + probability
        mixture_weights = (1.0 - hard_mix) * probability + hard_mix * straight_through

        forensic = image if forensic_image is None else forensic_image
        outputs = [
            _split_expert_output(expert(image, forensic_image=forensic))
            for expert in self.experts
        ]
        masks, classes, auxiliary, edges = zip(*outputs)
        mixed_auxiliary = None
        if auxiliary[0] is not None:
            if any(value is None or len(value) != len(auxiliary[0]) for value in auxiliary):
                raise ValueError("all experts must expose identical auxiliary heads")
            mixed_auxiliary = [
                _weighted_sum([value[level] for value in auxiliary if value is not None],
                              mixture_weights)
                for level in range(len(auxiliary[0]))
            ]
        mixed_edge = None
        if edges[0] is not None:
            if any(value is None for value in edges):
                raise ValueError("all experts must expose identical edge heads")
            mixed_edge = _weighted_sum([value for value in edges if value is not None],
                                       mixture_weights)
        return DenseMoEOutput(
            mask_logits=_weighted_sum(masks, mixture_weights),
            cls_logits=_weighted_sum(classes, mixture_weights),
            aux_logits=mixed_auxiliary,
            edge_logits=mixed_edge,
            router_logits=router_logits,
            probabilities=probability,
            mixture_weights=mixture_weights,
        )

    def forward(
        self,
        image: torch.Tensor,
        forensic_image: torch.Tensor | None = None,
        *,
        forced_route: int | None = None,
        return_route: bool = False,
    ):
        """Run the router and only the top-1 expert for each image."""
        router_logits = self.route_logits(image)
        route = router_logits.argmax(dim=1)
        if forced_route is not None:
            if not 0 <= forced_route < self.num_experts:
                raise ValueError(f"invalid forced route: {forced_route}")
            route = torch.full_like(route, forced_route)

        # Under autocast the input stays FP32 while expert outputs may be BF16
        # or FP16. Allocate the routing buffers from the first expert output so
        # index_copy_ always receives identical device and dtype tensors.
        mask_logits = None
        cls_logits = None
        forensic = image if forensic_image is None else forensic_image
        for route_id, expert in enumerate(self.experts):
            indices = torch.nonzero(route == route_id, as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            output = expert(
                image.index_select(0, indices),
                forensic_image=forensic.index_select(0, indices),
            )
            selected_mask, selected_cls = output[:2]
            if mask_logits is None:
                mask_logits = selected_mask.new_empty(
                    (image.shape[0], *selected_mask.shape[1:])
                )
                cls_logits = selected_cls.new_empty(
                    (image.shape[0], *selected_cls.shape[1:])
                )
            mask_logits.index_copy_(0, indices, selected_mask)
            assert cls_logits is not None
            cls_logits.index_copy_(0, indices, selected_cls)
        if mask_logits is None or cls_logits is None:
            raise RuntimeError("cannot route an empty batch")
        if return_route:
            return mask_logits, cls_logits, route
        return mask_logits, cls_logits


# Keep the old public name as a compatibility alias for external notebooks.
HardRoutedMoE = SoftToHardMoE


def build_moe(*, encoder_weights: str | None = "imagenet",
              deep_supervision: bool = True,
              num_experts: int = NUM_EXPERTS) -> SoftToHardMoE:
    if num_experts != NUM_EXPERTS:
        raise ValueError(f"v6 contract requires exactly {NUM_EXPERTS} experts")
    return SoftToHardMoE(
        ImageRouter(num_experts=num_experts),
        [build_expert(encoder_weights=encoder_weights, deep_supervision=deep_supervision)
         for _ in range(num_experts)],
    )


def checkpoint_state(checkpoint: Mapping[str, object], *, use_ema: bool = True
                     ) -> Mapping[str, torch.Tensor]:
    """Prefer EMA while accepting the repository's supported checkpoint shapes."""
    keys = ("ema", "model", "state_dict") if use_ema else ("model", "state_dict", "ema")
    for key in keys:
        state = checkpoint.get(key)
        if isinstance(state, Mapping):
            return state  # type: ignore[return-value]
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint  # type: ignore[return-value]
    raise ValueError("checkpoint contains no model/EMA state_dict")
