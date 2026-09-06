"""Native-1024 wavelet-packed MaxViT segmentation model.

The fixed Haar transform preserves every input pixel while moving the spatial
grid from 1024 to 512.  MaxViT therefore sees global context at its supported
resolution and receives the high-frequency bands as ordinary learned inputs,
not through a separate shallow forensic CNN.
"""

from __future__ import annotations

import copy
from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


NATIVE_DETAIL_STD = (
    0.01952619763801389,
    0.019432356774813375,
    0.01893188533582509,
    0.022214256209713935,
    0.022147843825984767,
    0.021546806494133437,
    0.00719752035084921,
    0.007204589018698825,
    0.0070938457783130205,
)


def _require_image_tensor(tensor: torch.Tensor) -> None:
    if tensor.ndim != 4:
        raise ValueError(f"expected BCHW tensor, got {tuple(tensor.shape)}")
    if tensor.shape[-2] % 2 or tensor.shape[-1] % 2:
        raise ValueError(f"Haar requires even H/W, got {tuple(tensor.shape[-2:])}")


def haar_pack(image: torch.Tensor) -> torch.Tensor:
    """Return channels ordered as LL[3], LH[3], HL[3], HH[3]."""

    _require_image_tensor(image)
    a = image[..., 0::2, 0::2]
    b = image[..., 0::2, 1::2]
    c = image[..., 1::2, 0::2]
    d = image[..., 1::2, 1::2]
    return torch.cat(
        ((a + b + c + d) * 0.25,
         (a + b - c - d) * 0.25,
         (a - b + c - d) * 0.25,
         (a - b - c + d) * 0.25),
        dim=1,
    )


def haar_unpack(packed: torch.Tensor) -> torch.Tensor:
    """Invert :func:`haar_pack` up to floating-point roundoff."""

    if packed.ndim != 4 or packed.shape[1] % 4:
        raise ValueError(f"expected BCHW with C divisible by 4, got {tuple(packed.shape)}")
    ll, lh, hl, hh = packed.chunk(4, dim=1)
    image = packed.new_empty(
        packed.shape[0], packed.shape[1] // 4,
        packed.shape[2] * 2, packed.shape[3] * 2,
    )
    image[..., 0::2, 0::2] = ll + lh + hl + hh
    image[..., 0::2, 1::2] = ll + lh - hl - hh
    image[..., 1::2, 0::2] = ll - lh + hl - hh
    image[..., 1::2, 1::2] = ll - lh - hl + hh
    return image


def expand_subpixel_output(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    upscale_factor: int = 2,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Repeat one donor logit over all subpixel phases."""

    if weight.ndim != 4:
        raise ValueError(f"expected OIHW weight, got {tuple(weight.shape)}")
    repeats = upscale_factor * upscale_factor
    expanded_weight = weight.repeat_interleave(repeats, dim=0)
    expanded_bias = None if bias is None else bias.repeat_interleave(repeats, dim=0)
    return expanded_weight, expanded_bias


class SplitWaveletInputConv(nn.Module):
    """Pretrained LL convolution plus independent zero-init detail convolution."""

    def __init__(self, ll: nn.Conv2d, detail: nn.Conv2d) -> None:
        super().__init__()
        self.ll = ll
        self.detail = detail

    @classmethod
    def from_rgb_conv(
        cls,
        rgb: nn.Conv2d,
        detail_channels: int = 9,
        detail_trainable: bool = True,
    ) -> "SplitWaveletInputConv":
        if rgb.in_channels != 3 or rgb.groups != 1:
            raise ValueError("wavelet split requires an ordinary RGB convolution")
        # Deepcopy is essential: timm uses Conv2dSame with a custom dynamic
        # forward. Reconstructing nn.Conv2d silently changes 512 -> 255.
        ll = copy.deepcopy(rgb)
        detail = copy.deepcopy(rgb)
        detail.in_channels = detail_channels
        detail.weight = nn.Parameter(
            rgb.weight.new_zeros(rgb.out_channels, detail_channels, *rgb.kernel_size),
            requires_grad=detail_trainable,
        )
        detail.bias = None
        return cls(ll, detail)

    @property
    def in_channels(self) -> int:
        return self.ll.in_channels + self.detail.in_channels

    @property
    def out_channels(self) -> int:
        return self.ll.out_channels

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        if packed.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {packed.shape[1]}")
        return self.ll(packed[:, :3]) + self.detail(packed[:, 3:])


class WaveletMaxVitSegmenter(nn.Module):
    """Full MaxViT over lossless Haar coefficients from native 1024 RGB."""

    def __init__(
        self,
        *,
        encoder: str = "tu-maxvit_tiny_tf_512.in1k",
        encoder_weights: str | None = None,
        decoder_channels: tuple[int, ...] = (128, 64, 32, 16, 8),
        native_size: int = 1024,
        detail_std: tuple[float, ...] = NATIVE_DETAIL_STD,
        deep_supervision: bool = True,
        detail_trainable: bool = True,
        detail_skip: bool = False,
    ) -> None:
        super().__init__()
        if native_size % 2:
            raise ValueError("native_size must be even")
        if len(detail_std) != 9 or any(value <= 0 for value in detail_std):
            raise ValueError("detail_std must contain nine positive values")
        if detail_skip and not detail_trainable:
            raise ValueError("detail skip requires the trainable detail variant")
        self.native_size = native_size
        self.encoder_size = native_size // 2
        self.detail_std = tuple(float(value) for value in detail_std)
        self.deep_supervision = deep_supervision
        self.net = smp.Unet(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=4,
            aux_params={"classes": 1, "dropout": 0.2, "pooling": "avg"},
            decoder_channels=decoder_channels,
            decoder_attention_type=None,
            img_size=self.encoder_size,
        )
        rgb_stem = self.net.encoder.model.stem.conv1
        if not isinstance(rgb_stem, nn.Conv2d):
            raise TypeError(f"unsupported MaxViT stem: {type(rgb_stem).__name__}")
        self.net.encoder.model.stem.conv1 = SplitWaveletInputConv.from_rgb_conv(
            rgb_stem, detail_trainable=detail_trainable
        )

        preprocessing = smp.encoders.get_preprocessing_params(
            encoder, pretrained="imagenet"
        )
        mean = torch.tensor((*preprocessing["mean"], *(0.0,) * 9), dtype=torch.float32)
        std = torch.tensor((*preprocessing["std"], *self.detail_std), dtype=torch.float32)
        self.register_buffer("input_mean", mean.view(1, 12, 1, 1))
        self.register_buffer("input_std", std.view(1, 12, 1, 1))
        self.aux_heads = nn.ModuleList([
            nn.Conv2d(channels, 1, kernel_size=1)
            for channels in decoder_channels[:-1]
        ])
        self.edge_head = nn.Conv2d(decoder_channels[-1], 4, kernel_size=3, padding=1)
        if detail_skip:
            with torch.random.fork_rng(devices=[]):
                self.detail_skip = nn.Conv2d(
                    9, decoder_channels[-1], kernel_size=1, bias=False
                )
                nn.init.zeros_(self.detail_skip.weight)
        else:
            self.detail_skip = None

    def detail_parameters(self) -> list[nn.Parameter]:
        parameters = list(self.net.encoder.model.stem.conv1.detail.parameters())
        if self.detail_skip is not None:
            parameters.extend(self.detail_skip.parameters())
        return parameters

    @staticmethod
    def is_detail_parameter(name: str) -> bool:
        return ".stem.conv1.detail." in name or name == "detail_skip.weight"

    def _decode_unet(
        self, features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        spatial_shapes = [feature.shape[2:] for feature in features][::-1]
        reversed_features = features[1:][::-1]
        decoded = self.net.decoder.center(reversed_features[0])
        skips = reversed_features[1:]
        stages = []
        for index, block in enumerate(self.net.decoder.blocks):
            height, width = spatial_shapes[index + 1]
            skip = skips[index] if index < len(skips) else None
            decoded = block(decoded, height, width, skip_connection=skip)
            stages.append(decoded)
        return decoded, stages

    def forward(self, image: torch.Tensor) -> tuple:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"expected Bx3xHxW, got {tuple(image.shape)}")
        if image.shape[-2:] != (self.native_size, self.native_size):
            raise ValueError(
                f"expected {self.native_size}x{self.native_size}, got {tuple(image.shape[-2:])}"
            )
        packed = haar_pack(image)
        normalized = (packed - self.input_mean) / self.input_std
        features = list(self.net.encoder(normalized))
        decoded, stages = self._decode_unet(features)
        if self.detail_skip is not None:
            decoded = decoded + self.detail_skip(normalized[:, 3:])
        mask_logits = F.pixel_shuffle(self.net.segmentation_head(decoded), 2)
        class_logits = self.net.classification_head(features[-1])
        if self.training and self.deep_supervision:
            aux_logits = [head(stage) for head, stage in zip(self.aux_heads, stages[:-1])]
            edge_logits = F.pixel_shuffle(self.edge_head(decoded), 2)
            return mask_logits, class_logits, aux_logits, edge_logits
        return mask_logits, class_logits


def resize_relative_position_bias(
    source: torch.Tensor, target_shape: tuple[int, ...]
) -> torch.Tensor:
    if source.ndim != 3 or len(target_shape) != 3:
        raise ValueError(f"expected 3D RPB, got {tuple(source.shape)} -> {target_shape}")
    if source.shape[0] != target_shape[0]:
        raise ValueError("relative-position attention-head count changed")
    return F.interpolate(
        source.unsqueeze(0).float(), size=target_shape[-2:],
        mode="bicubic", align_corners=False,
    ).squeeze(0).to(source.dtype)


def adapt_combined_state(
    model: nn.Module, donor_state: dict[str, torch.Tensor]
) -> dict[str, Any]:
    """Adapt a combined RGB checkpoint while preserving its initial function."""

    target_state = model.state_dict()
    loadable: dict[str, torch.Tensor] = {}
    report: dict[str, Any] = {
        "loaded_same_shape": [],
        "adapted_input": [],
        "adapted_subpixel": [],
        "adapted_relative_position": [],
        "skipped_shape": [],
        "unexpected": [],
        "loaded_target_keys": [],
    }
    for key, source in donor_state.items():
        if key.endswith("encoder.model.stem.conv1.weight"):
            prefix = key.removesuffix("weight")
            ll_key, detail_key = f"{prefix}ll.weight", f"{prefix}detail.weight"
            if ll_key in target_state and source.shape == target_state[ll_key].shape:
                loadable[ll_key] = source
                loadable[detail_key] = torch.zeros_like(target_state[detail_key])
                report["adapted_input"].append(key)
                continue
        if key.endswith("encoder.model.stem.conv1.bias"):
            ll_bias_key = f"{key.removesuffix('bias')}ll.bias"
            if ll_bias_key in target_state and source.shape == target_state[ll_bias_key].shape:
                loadable[ll_bias_key] = source
                report["adapted_input"].append(key)
                continue
        target = target_state.get(key)
        if target is None:
            report["unexpected"].append(key)
            continue
        if source.shape == target.shape:
            loadable[key] = source
            report["loaded_same_shape"].append(key)
            continue
        if (key.startswith("net.segmentation_head.") or key.startswith("edge_head.")):
            if source.shape[0] * 4 == target.shape[0] and source.shape[1:] == target.shape[1:]:
                if source.ndim == 4:
                    loadable[key], _ = expand_subpixel_output(source, None)
                elif source.ndim == 1:
                    loadable[key] = source.repeat_interleave(4)
                else:
                    report["skipped_shape"].append(key)
                    continue
                report["adapted_subpixel"].append(key)
                continue
        if (key.endswith("relative_position_bias_table") and source.ndim == 3
                and target.ndim == 3 and source.shape[0] == target.shape[0]):
            loadable[key] = resize_relative_position_bias(source, tuple(target.shape))
            report["adapted_relative_position"].append(key)
            continue
        report["skipped_shape"].append(key)

    incompatible = model.load_state_dict(loadable, strict=False)
    report["loaded_target_keys"] = sorted(loadable)
    report["missing_after_partial_load"] = list(incompatible.missing_keys)
    return report


def assert_complete_adaptation(model: nn.Module, report: dict[str, Any]) -> None:
    """Fail if a trainable target tensor did not come from the donor mapping."""

    loaded = set(report["loaded_target_keys"])
    missing = sorted(
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and name not in loaded
    )
    if missing:
        raise RuntimeError(
            "trainable target parameters were not donor-initialized: "
            + ", ".join(missing[:10])
        )


def compact_adaptation_report(report: dict[str, Any]) -> dict[str, Any]:
    """JSON-friendly summary persisted with every training run."""

    return {
        "loaded_same_shape": len(report["loaded_same_shape"]),
        "adapted_input": report["adapted_input"],
        "adapted_subpixel": report["adapted_subpixel"],
        "adapted_relative_position_count": len(report["adapted_relative_position"]),
        "skipped_shape": report["skipped_shape"],
        "unexpected": report["unexpected"],
        "missing_after_partial_load": report["missing_after_partial_load"],
    }
