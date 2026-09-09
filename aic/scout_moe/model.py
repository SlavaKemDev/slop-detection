"""EfficientNet-B3 U-Net scout with spatial evidence and routing heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from aic.model import ForensicFeatures


@dataclass
class ScoutOutput:
    mask_logits: torch.Tensor
    fake_logits: torch.Tensor
    area_logits: torch.Tensor
    route_logits: torch.Tensor
    confidence_logits: torch.Tensor
    aux_logits: list[torch.Tensor] | None
    edge_logits: torch.Tensor | None


class ScoutRouter(nn.Module):
    """Cheap segmenter whose evidence selects one expensive expert.

    ``forward`` intentionally keeps the ordinary ``(mask, cls)`` contract so
    the native validation machinery can evaluate the scout. Training and route
    export use ``forward_all`` to access the auxiliary selector heads.
    """

    def __init__(
        self,
        encoder: str = "timm-efficientnet-b3",
        encoder_weights: str | None = "imagenet",
        decoder_channels: tuple[int, ...] = (32, 16, 8, 8, 8),
        selector_hidden: tuple[int, int] = (128, 64),
        area_classes: int = 4,
        use_forensic_stem: bool = True,
        forensic_activation: str = "abs",
        deep_supervision: bool = True,
    ) -> None:
        super().__init__()
        if len(decoder_channels) != 5:
            raise ValueError("Scout U-Net requires five decoder channel widths")
        self.encoder_name = encoder
        self.decoder_channels = tuple(decoder_channels)
        self.deep_supervision = deep_supervision
        self.net = smp.Unet(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            decoder_channels=self.decoder_channels,
            decoder_attention_type=None,
            aux_params=None,
        )
        preprocessing = smp.encoders.get_preprocessing_params(
            encoder, pretrained="imagenet"
        )
        self.register_buffer(
            "input_mean",
            torch.tensor(preprocessing["mean"], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "input_std",
            torch.tensor(preprocessing["std"], dtype=torch.float32).view(1, 3, 1, 1),
        )

        final_channels = self.decoder_channels[-1]
        self.forensic = ForensicFeatures(forensic_activation) if use_forensic_stem else None
        self.forensic_fusion = (
            nn.Conv2d(16, final_channels, kernel_size=1) if self.forensic is not None else None
        )
        if self.forensic_fusion is not None:
            nn.init.zeros_(self.forensic_fusion.weight)
            nn.init.zeros_(self.forensic_fusion.bias)

        self.confidence_head = nn.Sequential(
            nn.Conv2d(final_channels, final_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(final_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(final_channels, 1, kernel_size=1),
        )
        self.aux_heads = nn.ModuleList([
            nn.Conv2d(channels, 1, kernel_size=1)
            for channels in self.decoder_channels[:-1]
        ]) if deep_supervision else nn.ModuleList()
        self.edge_head = (
            nn.Conv2d(final_channels, 1, kernel_size=3, padding=1)
            if deep_supervision else None
        )

        encoder_channels = int(self.net.encoder.out_channels[-1])
        self.global_projection = nn.Sequential(
            nn.LayerNorm(encoder_channels),
            nn.Linear(encoder_channels, 96),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        # 96 global + 8 confidence-weighted local + 12 map statistics.
        selector_in = 96 + self.decoder_channels[2] + 12
        first, second = selector_hidden
        self.selector = nn.Sequential(
            nn.LayerNorm(selector_in),
            nn.Linear(selector_in, first),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(first, second),
            nn.SiLU(),
            nn.Dropout(0.1),
        )
        self.fake_head = nn.Linear(second, 1)
        self.area_head = nn.Linear(second, area_classes)
        self.route_head = nn.Linear(second, 2)

    def _decode(self, features: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        spatial_shapes = [feature.shape[2:] for feature in features][::-1]
        reversed_features = features[1:][::-1]
        x = self.net.decoder.center(reversed_features[0])
        skips = reversed_features[1:]
        stages: list[torch.Tensor] = []
        for index, block in enumerate(self.net.decoder.blocks):
            height, width = spatial_shapes[index + 1]
            skip = skips[index] if index < len(skips) else None
            x = block(x, height, width, skip_connection=skip)
            stages.append(x)
        return x, stages

    @staticmethod
    def _map_statistics(
        mask_probability: torch.Tensor, confidence: torch.Tensor
    ) -> torch.Tensor:
        # Pooling on 80x80 retains tiny regions without sorting 102k pixels.
        mask = F.adaptive_avg_pool2d(mask_probability, (80, 80)).flatten(1)
        conf = F.adaptive_avg_pool2d(confidence, (80, 80)).flatten(1)
        weights = conf.clamp_min(1e-4)
        weights = weights / weights.sum(dim=1, keepdim=True)
        weighted_mean = (weights * mask).sum(1, keepdim=True)
        weighted_rms = (weights * mask.square()).sum(1, keepdim=True).sqrt()
        smooth_max = torch.logsumexp(mask + weights.log(), dim=1, keepdim=True)
        values = [weighted_mean, weighted_rms, smooth_max,
                  mask.mean(1, keepdim=True), mask.square().mean(1, keepdim=True).sqrt()]
        pixels = mask.shape[1]
        for fraction in (0.005, 0.01, 0.03, 0.08):
            k = max(1, round(pixels * fraction))
            values.append(mask.topk(k, dim=1).values.mean(1, keepdim=True))
        values.extend([
            conf.mean(1, keepdim=True),
            conf.square().mean(1, keepdim=True).sqrt(),
            conf.amax(1, keepdim=True),
        ])
        return torch.cat(values, dim=1)

    def forward_all(
        self, image: torch.Tensor, forensic_image: torch.Tensor | None = None
    ) -> ScoutOutput:
        raw = image if forensic_image is None else forensic_image
        normalized = (image - self.input_mean) / self.input_std
        features = self.net.encoder(normalized)
        decoded, stages = self._decode(features)
        if self.forensic is not None:
            noise = self.forensic(raw)
            noise = F.interpolate(noise, decoded.shape[-2:], mode="bilinear", align_corners=False)
            decoded = decoded + self.forensic_fusion(noise)

        mask_logits = self.net.segmentation_head(decoded)
        confidence_logits = self.confidence_head(decoded)
        mask_probability = torch.sigmoid(mask_logits)
        confidence = torch.sigmoid(confidence_logits)

        global_features = self.global_projection(features[-1].mean(dim=(-2, -1)))
        local_map = stages[2]
        local_confidence = F.interpolate(
            confidence, local_map.shape[-2:], mode="bilinear", align_corners=False
        )
        local_weights = local_confidence / local_confidence.sum(
            dim=(-2, -1), keepdim=True
        ).clamp_min(1e-6)
        local_features = (local_map * local_weights).sum(dim=(-2, -1))
        statistics = self._map_statistics(mask_probability, confidence)
        selector_features = self.selector(torch.cat(
            [global_features, local_features, statistics], dim=1
        ))

        aux_logits = (
            [head(stage) for head, stage in zip(self.aux_heads, stages[:-1])]
            if self.training and self.deep_supervision else None
        )
        edge_logits = self.edge_head(decoded) if self.training and self.edge_head else None
        return ScoutOutput(
            mask_logits=mask_logits,
            fake_logits=self.fake_head(selector_features),
            area_logits=self.area_head(selector_features),
            route_logits=self.route_head(selector_features),
            confidence_logits=confidence_logits,
            aux_logits=aux_logits,
            edge_logits=edge_logits,
        )

    def forward(
        self, image: torch.Tensor, forensic_image: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.forward_all(image, forensic_image)
        return output.mask_logits, output.fake_logits


def build_scout(**kwargs) -> ScoutRouter:
    return ScoutRouter(**kwargs)
