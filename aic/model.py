"""Модель: энкодер-декодер сегментации плюс голова классификации кадра.

Голова классификации нужна метрике напрямую. AIC — гармоническое среднее Dice по
positive и (1 - FPR) по negative, а ложной тревогой считается предсказание
площадью от 1% кадра. Обнулять маску по решению отдельной головы надёжнее, чем
надеяться, что пиксельные вероятности сами окажутся ниже порога.

Опциональный forensic-стем добавляет к RGB высокочастотные остатки (фиксированные
фильтры SRM и обучаемая свёртка Bayar) — стандартный приём для поиска следов
пересжатия и ресемплинга на границе вставки.
"""

from __future__ import annotations

import copy

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IMAGENET_MEAN, IMAGENET_STD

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
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 1e-3
        )
        self.center = kernel_size // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.clone()
        w[:, :, self.center, self.center] = 0.0
        w = w / (w.sum(dim=(2, 3), keepdim=True) + 1e-8)
        w[:, :, self.center, self.center] = -1.0
        return F.conv2d(x, w, padding=self.center)


class ForensicStem(nn.Module):
    """RGB плюс высокочастотные остатки, сжатые обратно до 3 каналов.

    Выход остаётся трёхканальным, чтобы предобученный на ImageNet энкодер
    подключался без изменений и не терял веса первого слоя.
    """

    def __init__(self):
        super().__init__()
        srm = torch.zeros(9, 3, 5, 5)
        for i, (kernel, scale) in enumerate(zip(_SRM_KERNELS, _SRM_SCALES)):
            k = torch.tensor(kernel, dtype=torch.float32) / scale
            for c in range(3):
                srm[i * 3 + c, c] = k
        self.register_buffer("srm", srm)
        self.bayar = BayarConv2d(3, 3, 5)
        # 3 (RGB) + 9 (SRM) + 3 (Bayar) -> 3, чтобы вход энкодера не менялся
        self.mix = nn.Conv2d(15, 3, kernel_size=1)
        nn.init.zeros_(self.mix.bias)
        with torch.no_grad():
            # Инициализация как «пропустить RGB дальше»: обучение стартует
            # с обычной картинки, а вклад остатков нарастает постепенно
            self.mix.weight.zero_()
            for c in range(3):
                self.mix.weight[c, c, 0, 0] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual_srm = F.conv2d(x, self.srm, padding=2)
        residual_bayar = self.bayar(x)
        return self.mix(torch.cat([x, residual_srm, residual_bayar], dim=1))


class ForensicFeatures(nn.Module):
    """Absolute SRM/Bayar residuals of raw RGB, pooled before decoder fusion."""

    def __init__(self):
        super().__init__()
        srm = torch.zeros(9, 3, 5, 5)
        for i, (kernel, scale) in enumerate(zip(_SRM_KERNELS, _SRM_SCALES)):
            for c in range(3):
                srm[i * 3 + c, c] = torch.tensor(kernel, dtype=torch.float32) / scale
        self.register_buffer("srm", srm)
        self.bayar = BayarConv2d(3, 3, 5)
        with torch.no_grad():
            self.bayar.weight.fill_(1. / 24)
            self.bayar.weight[:, :, 2, 2] = 0.
        self.project = nn.Sequential(nn.Conv2d(12, 16, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(16), nn.SiLU(inplace=True))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        residuals = torch.cat([F.conv2d(raw, self.srm, padding=2), self.bayar(raw)], dim=1).abs()
        return self.project(F.avg_pool2d(residuals, kernel_size=4, stride=4))


class ManipulationSegmenter(nn.Module):
    """Сегментатор с дополнительной головой «есть ли правка на кадре»."""

    def __init__(
        self,
        encoder: str = "timm-efficientnet-b4",
        decoder: str = "unet",
        encoder_weights: str | None = "imagenet",
        use_forensic_stem: bool = True,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
        num_experts: int = 1,
        encoder_normalization: bool = False,
        forensic_fusion: bool = False,
        img_size: int | None = None,
    ):
        super().__init__()
        if num_experts not in (1, 2, 3):
            raise ValueError("num_experts должен быть 1, 2 или 3")
        if forensic_fusion and (decoder != "unet" or num_experts not in (1, 2) or not use_forensic_stem):
            raise ValueError("forensic_fusion requires UNet, one/two experts and an enabled forensic branch")
        aux_params = {"classes": 1, "dropout": 0.2, "pooling": "avg"}
        common = dict(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            aux_params=aux_params,
        )
        if encoder.startswith("tu-") and img_size is not None:
            common["img_size"] = img_size
        if decoder == "unet":
            self.net = smp.Unet(decoder_channels=decoder_channels, **common)
        elif decoder == "unetplusplus":
            self.net = smp.UnetPlusPlus(decoder_channels=decoder_channels, **common)
        elif decoder == "fpn":
            self.net = smp.FPN(**common)
        elif decoder == "deeplabv3plus":
            self.net = smp.DeepLabV3Plus(**common)
        else:
            raise ValueError(f"неизвестный декодер: {decoder}")

        self.encoder_normalization = encoder_normalization
        if encoder_normalization:
            # SMP's tu registry is local; its ordinary helper can fetch HF config.
            params = (smp.encoders.get_preprocessing_params(encoder, pretrained="imagenet")
                      if encoder.startswith("tu-") else smp.encoders.pretrained_settings[encoder]["imagenet"])
            mean = torch.tensor(params["mean"], dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(params["std"], dtype=torch.float32).view(1, 3, 1, 1)
            self.register_buffer("normalization_gain", torch.as_tensor(IMAGENET_STD).view(1, 3, 1, 1) / std,
                                 persistent=False)
            self.register_buffer("normalization_bias", (torch.as_tensor(IMAGENET_MEAN).view(1, 3, 1, 1) - mean) / std,
                                 persistent=False)
        self.forensic_fusion = forensic_fusion
        self.stem = ForensicStem() if use_forensic_stem and not forensic_fusion else None
        self.forensic = ForensicFeatures() if forensic_fusion else None
        self.forensic_mix = nn.Conv2d(16, decoder_channels[-1], 1) if forensic_fusion else None
        if forensic_fusion:
            nn.init.zeros_(self.forensic_mix.weight)
            nn.init.zeros_(self.forensic_mix.bias)
            self.register_buffer("raw_mean", torch.as_tensor(IMAGENET_MEAN).view(1, 3, 1, 1).clone(), persistent=False)
            self.register_buffer("raw_std", torch.as_tensor(IMAGENET_STD).view(1, 3, 1, 1).clone(), persistent=False)
        self.num_experts = num_experts
        self.router = (nn.Linear(self.net.encoder.out_channels[-1], num_experts)
                       if num_experts > 1 else None)
        self.extra_decoders = nn.ModuleList(
            copy.deepcopy(self.net.decoder) for _ in range(num_experts - 1)
        )
        self.extra_segmentation_heads = nn.ModuleList(
            copy.deepcopy(self.net.segmentation_head) for _ in range(num_experts - 1)
        )

    def forward(self, x: torch.Tensor, expert_index: torch.Tensor | None = None,
                return_router: bool = False) -> tuple:
        """Общий энкодер и top-1 декодер; expert_index задаётся только при обучении.

        Router обучается отдельно по семействам генераторов из train metadata;
        обычный вызов модели требует только RGB и возвращает прежние две головы.
        """
        if expert_index is not None:
            if (expert_index.shape != (x.shape[0],)
                    or expert_index.dtype not in (torch.int32, torch.int64)
                    or (expert_index < 0).any() or (expert_index >= self.num_experts).any()):
                raise ValueError("expert_index: один целочисленный маршрут [0, num_experts) на кадр")
        if self.forensic_fusion:
            raw = x * self.raw_std + self.raw_mean
        if self.encoder_normalization:
            x = x * self.normalization_gain + self.normalization_bias
        if self.forensic_fusion and self.router is None:
            self.net.check_input_shape(x)
            features = self.net.encoder(x)
            decoded = self.net.decoder(features)
            noise = F.interpolate(self.forensic(raw), size=decoded.shape[-2:], mode="bilinear", align_corners=False)
            decoded = decoded + self.forensic_mix(noise)
            outputs = self.net.segmentation_head(decoded), self.net.classification_head(features[-1])
            return (*outputs, None) if return_router else outputs
        if self.stem is not None:
            x = self.stem(x)
        if self.router is None:
            mask_logits, cls_logits = self.net(x)
            return (mask_logits, cls_logits, None) if return_router else (mask_logits, cls_logits)

        self.net.check_input_shape(x)
        features = self.net.encoder(x)
        router_logits = self.router(features[-1].mean(dim=(2, 3)))
        routes = router_logits.argmax(dim=1) if expert_index is None else expert_index.to(x.device)
        cls_logits = self.net.classification_head(features[-1])
        if self.forensic_fusion:
            noise = F.interpolate(self.forensic(raw), size=x.shape[-2:], mode="bilinear", align_corners=False)
            forensic_residual = self.forensic_mix(noise)
        mask_logits = features[-1].new_empty((x.shape[0], 1, x.shape[2], x.shape[3]))
        decoders = [self.net.decoder, *self.extra_decoders]
        heads = [self.net.segmentation_head, *self.extra_segmentation_heads]
        for expert, (decoder, head) in enumerate(zip(decoders, heads)):
            indices = torch.where(routes == expert)[0]
            if indices.numel():
                decoded = decoder([feature[indices] for feature in features])
                if self.forensic_fusion:
                    decoded = decoded + forensic_residual[indices]
                mask_logits[indices] = head(decoded)
        if return_router:
            return mask_logits, cls_logits, router_logits
        return mask_logits, cls_logits


def build_model(**kwargs) -> ManipulationSegmenter:
    return ManipulationSegmenter(**kwargs)


def init_experts_from_single(model: ManipulationSegmenter, checkpoint: dict,
                            target_args: dict, manifest_sha256: str) -> str:
    """Copy a validated single expert into one/two heads, preserving a fresh router."""
    saved = checkpoint["args"]
    if (model.num_experts not in (1, 2) or target_args.get("num_experts") != model.num_experts
            or saved.get("num_experts", 1) != 1):
        raise ValueError("Warm start requires a single-expert parent and a one/two-expert target")
    if not manifest_sha256 or checkpoint.get("manifest_sha256") != manifest_sha256:
        raise ValueError("Warm-start parent uses a different training manifest/split")
    for key in ("encoder", "decoder", "no_forensic_stem", "size"):
        if key not in saved or key not in target_args or saved[key] != target_args[key]:
            raise ValueError(f"Warm-start architecture differs: {key}")
    if (tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16)))
            != tuple(target_args.get("decoder_channels", (256, 128, 64, 32, 16)))):
        raise ValueError("Warm-start architecture differs: decoder_channels")
    if (saved.get("encoder_normalization", False) != target_args.get("encoder_normalization", False)
            or model.encoder_normalization != target_args.get("encoder_normalization", False)):
        raise ValueError("Warm-start architecture differs: encoder_normalization")
    if (saved.get("forensic_fusion", False) != target_args.get("forensic_fusion", False)
            or model.forensic_fusion != target_args.get("forensic_fusion", False)):
        raise ValueError("Warm-start architecture differs: forensic_fusion")
    source = "ema" if checkpoint.get("ema") else "model"
    state = checkpoint[source]
    target = model.state_dict()
    shared = {key for key in target if not key.startswith(
        ("router.", "extra_decoders.", "extra_segmentation_heads."))}
    if set(state) != shared:
        raise ValueError("Warm-start parent state keys differ from the single-expert architecture")
    expanded = {}
    for key, destination in target.items():
        source_key = key
        if key.startswith("extra_decoders.0."):
            source_key = "net.decoder." + key[len("extra_decoders.0."):]
        elif key.startswith("extra_segmentation_heads.0."):
            source_key = "net.segmentation_head." + key[len("extra_segmentation_heads.0."):]
        value = destination if key.startswith("router.") else state[source_key]
        if (not isinstance(value, torch.Tensor) or value.is_meta or value.shape != destination.shape
                or value.dtype != destination.dtype or value.layout != destination.layout):
            raise ValueError(f"Warm-start tensor differs: {source_key}")
        expanded[key] = value
    # Validate every tensor before copying; load_state_dict keeps independent head storage.
    model.load_state_dict(expanded, strict=True)
    return source


class ModelEma:
    """Экспоненциальное сглаживание весов — стабилизирует итоговое качество."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        import copy

        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        esd = self.module.state_dict()
        floating = [v for v in esd.values() if v.dtype.is_floating_point]
        storages = {(v.device, v.untyped_storage().data_ptr()) for v in floating}
        # Low precision changes foreach rounding; shared storage needs sequential updates.
        if (any(v.dtype != torch.float32 for v in floating)
                or any(v.dtype != msd[k].dtype for k, v in esd.items())
                or len(storages) != len(floating)):
            for k, v in esd.items():
                if v.dtype.is_floating_point:
                    v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
                else:
                    v.copy_(msd[k])
            return
        current = [msd[k].detach() for k, v in esd.items() if v.dtype.is_floating_point]
        if floating:
            torch._foreach_mul_(floating, self.decay)
            torch._foreach_add_(floating, current, alpha=1.0 - self.decay)
        integer = [v for v in esd.values() if not v.dtype.is_floating_point]
        if integer:
            torch._foreach_copy_(integer, [msd[k] for k, v in esd.items() if not v.dtype.is_floating_point])
