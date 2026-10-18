"""Модель: энкодер-декодер сегментации плюс голова классификации кадра.

Голова классификации нужна метрике напрямую. AIC — гармоническое среднее Dice по
positive и (1 - FPR) по negative, а ложной тревогой считается предсказание
площадью от 1% кадра. Обнулять маску по решению отдельной головы надёжнее, чем
надеяться, что пиксельные вероятности сами окажутся ниже порога.

Опциональная forensic-ветка извлекает из ненормализованного RGB высокочастотные
остатки (фиксированные SRM и обучаемая свёртка Bayar) и подмешивает их в
декодер. Поэтому pretrained encoder получает ровно ожидаемую нормализацию, а
слабый forensic-сигнал не приходится сжимать обратно в три входных канала.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

# Три классических остаточных фильтра SRM
_SRM_KERNELS = [
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
     [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
]
_SRM_SCALES = [4.0, 12.0, 2.0]


class BayarConv2d(nn.Module):
    """Свёртка с ограничением: центр равен -1, остальные веса в сумме дают 1.

    Такое ограничение заставляет фильтр выучивать предсказание пикселя по соседям,
    то есть отзываться на нарушения локальной статистики, а не на содержимое.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        self.center = kernel_size // 2
        initial = torch.full(
            (out_channels, in_channels, kernel_size, kernel_size),
            1.0 / (kernel_size * kernel_size - 1),
        )
        initial[:, :, self.center, self.center] = 0.0
        self.weight = nn.Parameter(initial)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.clone()
        w[:, :, self.center, self.center] = 0.0
        w = w / (w.sum(dim=(2, 3), keepdim=True) + 1e-8)
        w[:, :, self.center, self.center] = -1.0
        return F.conv2d(x, w, padding=self.center)


class ForensicFeatures(nn.Module):
    """SRM/Bayar-признаки на сетке H/4 для дешёвой fusion в декодере.

    Нелинейность применяется до уменьшения разрешения: иначе положительные и
    отрицательные high-pass отклики взаимно уничтожаются в average pooling.
    """

    def __init__(self, activation: str = "abs"):
        super().__init__()
        if activation not in {"abs", "logabs", "square", "tlu"}:
            raise ValueError(f"неизвестная forensic-нелинейность: {activation}")
        self.activation = activation
        srm = torch.zeros(9, 3, 5, 5)
        for i, (kernel, scale) in enumerate(zip(_SRM_KERNELS, _SRM_SCALES)):
            k = torch.tensor(kernel, dtype=torch.float32) / scale
            for c in range(3):
                srm[i * 3 + c, c] = k
        self.register_buffer("srm", srm)
        # Keep the donor buffer/state keys; select its nonzero channel connections.
        self.register_buffer("_srm_order", torch.tensor([0, 3, 6, 1, 4, 7, 2, 5, 8]),
                             persistent=False)
        self.register_buffer("_srm_channels", torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2]),
                             persistent=False)
        self.bayar = BayarConv2d(3, 3, 5)
        self.project = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=3, padding=1,
                      stride=(4 if activation == "tlu" else 1), bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )

    def srm_residuals(self, x: torch.Tensor) -> torch.Tensor:
        kernels = self.srm[self._srm_order, self._srm_channels].unsqueeze(1)
        grouped = F.conv2d(x, kernels, padding=2, groups=3)
        # groups=3 is channel-major; pretrained project expects kernel-major.
        return grouped.reshape(x.shape[0], 3, 3, *x.shape[-2:]).transpose(1, 2).reshape(
            x.shape[0], 9, *x.shape[-2:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residuals = torch.cat([
            self.srm_residuals(x),
            self.bayar(x),
        ], dim=1)
        if self.activation == "abs":
            residuals = residuals.abs()
        elif self.activation == "logabs":
            residuals = torch.log1p(residuals.abs())
        elif self.activation == "square":
            residuals = residuals.square()
        else:
            # Для signed TLU используем обучаемый stride-downsample вместо
            # average pooling, который снова погасил бы остатки.
            return self.project(residuals.clamp(-3.0, 3.0))
        residuals = F.avg_pool2d(residuals, kernel_size=4, stride=4)
        return self.project(residuals)


class ManipulationSegmenter(nn.Module):
    """Сегментатор с дополнительной головой «есть ли правка на кадре»."""

    def __init__(
        self,
        encoder: str = "timm-efficientnet-b4",
        decoder: str = "unet",
        encoder_weights: str | None = "imagenet",
        use_forensic_stem: bool = True,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
        decoder_attention: str | None = "scse",
        deep_supervision: bool = True,
        img_size: int | None = None,
        drop_path_rate: float = 0.0,
        forensic_activation: str = "abs",
        classifier_mode: str = "encoder",
        mask_evidence_fraction: float = 0.005,
        forensic_input_size: int | None = None,
        image_classifier: bool = True,
        input_unshuffle: int = 1,
    ):
        super().__init__()
        if classifier_mode not in {"encoder", "detached_mask", "joint_mask"}:
            raise ValueError(f"неизвестный classifier_mode: {classifier_mode}")
        self.classifier_mode = classifier_mode
        self.image_classifier = image_classifier
        if not image_classifier and classifier_mode != "encoder":
            raise ValueError("mask-aware classifier modes require image_classifier")
        self.mask_evidence_fraction = mask_evidence_fraction
        if forensic_input_size is not None:
            if forensic_input_size <= 0 or not use_forensic_stem:
                raise ValueError("forensic_input_size requires a positive size and forensic branch")
        self.forensic_input_size = forensic_input_size
        aux_params = ({"classes": 1, "dropout": 0.2, "pooling": "avg"}
                      if image_classifier else None)
        common = dict(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            aux_params=aux_params,
        )
        if encoder.startswith("tu-") and img_size is not None:
            common["img_size"] = img_size
        if encoder.startswith("tu-") and drop_path_rate > 0:
            common["drop_path_rate"] = drop_path_rate
        if decoder == "unet":
            self.net = smp.Unet(
                decoder_channels=decoder_channels,
                decoder_attention_type=decoder_attention,
                **common,
            )
        elif decoder == "unetplusplus":
            self.net = smp.UnetPlusPlus(
                decoder_channels=decoder_channels,
                decoder_attention_type=decoder_attention,
                **common,
            )
        elif decoder == "fpn":
            self.net = smp.FPN(**common)
        elif decoder == "deeplabv3plus":
            self.net = smp.DeepLabV3Plus(**common)
        else:
            raise ValueError(f"неизвестный декодер: {decoder}")
        # Lossless high-res input: the encoder sees an r-times larger RGB as r*r*3 channels on
        # its usual grid (pixel_unshuffle), so FLOPs stay those of the img_size encoder.
        self.input_unshuffle = input_unshuffle
        if input_unshuffle > 1:
            stem = next(m for m in self.net.encoder.modules()
                        if isinstance(m, nn.Conv2d) and m.in_channels == 3)
            r2 = input_unshuffle * input_unshuffle
            # Equal split over the r*r sub-pixels == the old conv on an r-times box-downscaled image.
            stem.weight = nn.Parameter(stem.weight.detach().repeat_interleave(r2, dim=1) / r2)
            stem.in_channels = 3 * r2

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
        self.decoder_name = decoder
        self.deep_supervision = deep_supervision and decoder == "unet"
        self.forensic = ForensicFeatures(forensic_activation) if use_forensic_stem else None
        if self.forensic is not None:
            final_channels = decoder_channels[-1]
            self.forensic_fusion = nn.Conv2d(16, final_channels, kernel_size=1)
            nn.init.zeros_(self.forensic_fusion.weight)
            nn.init.zeros_(self.forensic_fusion.bias)
        else:
            self.forensic_fusion = None

        if self.deep_supervision:
            self.aux_heads = nn.ModuleList([
                nn.Conv2d(channels, 1, kernel_size=1)
                for channels in decoder_channels[:-1]
            ])
            self.edge_head = nn.Conv2d(decoder_channels[-1], 1, kernel_size=3, padding=1)
        else:
            self.aux_heads = nn.ModuleList()
            self.edge_head = None

        self.cls_fusion = None
        if classifier_mode != "encoder":
            # Инициализация сохраняет старое encoder-only поведение. В default
            # detached-режиме image BCE не раздувает маленькую маску градиентом.
            self.cls_fusion = nn.Linear(2, 1)
            with torch.no_grad():
                self.cls_fusion.weight.copy_(torch.tensor([[1.0, 0.0]]))
                self.cls_fusion.bias.zero_()

    def _decode_unet(self, features: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """UNet decoder с доступом к промежуточным картам для train-only heads."""
        spatial_shapes = [feature.shape[2:] for feature in features][::-1]
        reversed_features = features[1:][::-1]
        x = self.net.decoder.center(reversed_features[0])
        skips = reversed_features[1:]
        stages = []
        for i, block in enumerate(self.net.decoder.blocks):
            height, width = spatial_shapes[i + 1]
            skip = skips[i] if i < len(skips) else None
            x = block(x, height, width, skip_connection=skip)
            stages.append(x)
        return x, stages

    def forward(self, x: torch.Tensor, forensic_image: torch.Tensor | None = None) -> tuple:
        if forensic_image is None and self.forensic_input_size is not None:
            raise ValueError("configured forensic input is required; refusing RGB fallback")
        if forensic_image is not None:
            if self.forensic is None:
                raise ValueError("forensic image supplied without a forensic branch")
            if (forensic_image.ndim != 4 or forensic_image.shape[:2] != x.shape[:2]
                    or forensic_image.device != x.device or forensic_image.dtype != x.dtype):
                raise ValueError("forensic input batch/channels/device/dtype mismatch")
            if self.forensic_input_size is not None and forensic_image.shape[-2:] != (
                    self.forensic_input_size, self.forensic_input_size):
                raise ValueError("forensic input spatial size mismatch")
        raw = x if forensic_image is None else forensic_image
        if self.input_unshuffle > 1 and forensic_image is None:
            # full-res SRM/Bayar would push the model over 100 GFLOPs; keep it on the encoder grid
            raw = F.avg_pool2d(raw, self.input_unshuffle)
        normalized = (x - self.input_mean) / self.input_std
        if self.input_unshuffle > 1:
            normalized = F.pixel_unshuffle(normalized, self.input_unshuffle)
        features = self.net.encoder(normalized)
        if self.decoder_name == "unet":
            decoded, stages = self._decode_unet(features)
        else:
            decoded = self.net.decoder(features)
            stages = []

        if self.forensic is not None:
            noise = self.forensic(raw)
            if (noise.is_cuda and noise.requires_grad and torch.is_grad_enabled()
                    and torch.are_deterministic_algorithms_enabled()):
                from .deterministic_ops import interpolate_bilinear
                noise = interpolate_bilinear(noise, decoded.shape[-2:])
            else:
                noise = F.interpolate(noise, size=decoded.shape[-2:], mode="bilinear",
                                      align_corners=False)
            decoded = decoded + self.forensic_fusion(noise)

        mask_logits = self.net.segmentation_head(decoded)
        cls_logits = (self.net.classification_head(features[-1])
                      if self.image_classifier else None)
        if self.cls_fusion is not None:
            k = max(1, round(mask_logits.shape[-2] * mask_logits.shape[-1]
                             * self.mask_evidence_fraction))
            mask_evidence = torch.topk(
                mask_logits.flatten(1), k=k, dim=1
            ).values.mean(1, keepdim=True)
            if self.classifier_mode == "detached_mask":
                mask_evidence = mask_evidence.detach()
            cls_logits = self.cls_fusion(torch.cat([cls_logits, mask_evidence], dim=1))

        if self.training and self.deep_supervision:
            aux_logits = [head(stage) for head, stage in zip(self.aux_heads, stages[:-1])]
            edge_logits = self.edge_head(decoded)
            return mask_logits, cls_logits, aux_logits, edge_logits
        return mask_logits, cls_logits


def build_model(architecture: str = "combined", **kwargs) -> nn.Module:
    if architecture == "combined":
        return ManipulationSegmenter(**kwargs)
    if architecture == "wavelet":
        from .wavelet import WaveletMaxVitSegmenter

        return WaveletMaxVitSegmenter(**kwargs)
    raise ValueError(f"неизвестная архитектура: {architecture}")


class ModelEma:
    """Экспоненциальное сглаживание весов — стабилизирует итоговое качество."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        import copy

        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

        self._ema_f: list[torch.Tensor] = []
        self._src_f: list[torch.Tensor] = []
        self._other: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._bound_to: int | None = None

    def _bind(self, model: nn.Module) -> None:
        source = model.state_dict()
        for key, value in self.module.state_dict().items():
            if value.dtype.is_floating_point:
                self._ema_f.append(value)
                self._src_f.append(source[key])
            else:
                self._other.append((value, source[key]))
        self._bound_to = id(model)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if self._bound_to != id(model):
            self._ema_f.clear()
            self._src_f.clear()
            self._other.clear()
            self._bind(model)
        torch._foreach_mul_(self._ema_f, self.decay)
        torch._foreach_add_(self._ema_f, self._src_f, alpha=1.0 - self.decay)
        for destination, source in self._other:
            destination.copy_(source)
