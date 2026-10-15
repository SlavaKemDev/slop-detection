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
import math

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


def mean_experts_enabled(saved: dict, best: dict | None = None) -> bool:
    """Validate the one inference-only probability-mean checkpoint policy."""
    enabled = saved.get("mean_experts", False)
    if type(enabled) is not bool:
        raise ValueError("mean_experts must be a bool")
    if enabled and (saved.get("num_experts", 1) != 2 or saved.get("decoder") != "unet"
            or saved.get("forensic_fusion", False) is not True or saved.get("no_forensic_stem", False)
            or saved.get("roi_policy") is not None
            or any(key in (best or {}) for key in ("threshold_expert0", "threshold_expert1"))):
        raise ValueError("mean_experts requires two forensic-fusion UNet heads, no ROI and scalar thresholds")
    return enabled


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
        mean_experts: bool = False,
    ):
        super().__init__()
        self.mean_experts = mean_experts_enabled(dict(mean_experts=mean_experts, num_experts=num_experts,
            decoder=decoder, forensic_fusion=forensic_fusion, no_forensic_stem=not use_forensic_stem))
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
        """Общий энкодер: default top-1, opt-in inference-only probability mean двух heads.

        Router обучается отдельно по семействам генераторов из train metadata;
        обычный вызов модели требует только RGB и возвращает прежние две головы.
        """
        if self.mean_experts and (self.training or expert_index is not None):
            raise ValueError("mean_experts is inference-only and forbids forced routes")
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
        if self.mean_experts:
            logits0 = self.net.segmentation_head(self.net.decoder(features) + forensic_residual)
            logits1 = self.extra_segmentation_heads[0](self.extra_decoders[0](features) + forensic_residual)
            probability = (torch.sigmoid(logits0.float()) + torch.sigmoid(logits1.float())) * .5
            if not torch.isfinite(probability).all():
                raise ValueError("Non-finite mean_experts probability")
            mask_logits = torch.logit(probability.clamp(torch.finfo(torch.float32).eps,
                                                       1-torch.finfo(torch.float32).eps))
            return (mask_logits, cls_logits, router_logits) if return_router else (mask_logits, cls_logits)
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


@torch.no_grad()
def init_roi_from_576(model: ManipulationSegmenter, checkpoint: dict, target_args: dict,
                      manifest_sha256: str, history: list) -> dict:
    """Transfer one completed EMA576 to fixed ROI448/384, resizing only its 22 bias tables."""
    fixed = "2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329"
    if manifest_sha256 != fixed or checkpoint.get("manifest_sha256") != fixed:
        raise ValueError("ROI transfer requires the exact frozen final manifest")
    saved = checkpoint.get("args", {})
    common = dict(encoder="tu-maxvit_tiny_tf_512.in1k", decoder="unet", num_experts=1,
                  no_forensic_stem=False, encoder_normalization=True, forensic_fusion=True,
                  positive_only_dice=True, prepared_index=True, native_val=True)
    for args in (saved, target_args):
        widths = args.get("decoder_channels") if isinstance(args, dict) else None
        if (not isinstance(args, dict)
                or any(type(args.get(key)) is not type(value) or args[key] != value for key, value in common.items())
                or not isinstance(widths, (tuple, list)) or tuple(widths) != (64, 32, 16, 8, 8)
                or any(type(width) is not int for width in widths)
                or args.get("v5_core_loss", False) is not False or args.get("limit_train") or args.get("limit_val")):
            raise ValueError("ROI transfer requires single normalized fusion MaxViT/slim64 positive-Dice native runs")
    if (type(saved.get("size")) is not int or saved["size"] != 576
            or type(saved.get("epochs")) is not int or saved["epochs"] != 16
            or saved.get("encoder_weights") != "imagenet" or saved.get("native_crop", False) is not False
            or saved.get("roi_warm_start", False) is not False or saved.get("roi_policy") is not None
            or saved.get("init_from") or saved.get("init_from_ema", False)
            or checkpoint.get("initialization") is not None or checkpoint.get("posthoc") is not None
            or "roi_coarse" in checkpoint):
        raise ValueError("ROI parent must be the cold ImageNet single576 sixteen-epoch run, without ROI/warm/v5")
    size = target_args.get("size")
    if (type(size) is not int or size not in (448, 384)
            or target_args.get("native_crop", False) is not (size == 384)
            or type(target_args.get("epochs")) is not int or target_args["epochs"] != 6
            or target_args.get("roi_warm_start") is not True or target_args.get("encoder_weights") != "none"
            or model.num_experts != 1 or not model.encoder_normalization or not model.forensic_fusion):
        raise ValueError("ROI target must be warm single A448 or native-crop B384, six epochs and encoder_weights=none")
    epoch, best = checkpoint.get("epoch"), checkpoint.get("best", {})
    if (not isinstance(history, list) or len(history) != 16
            or any(not isinstance(row, dict) or type(row.get("epoch")) is not int or row["epoch"] != i
                   or type(row.get("aic")) not in (int, float) or not math.isfinite(row["aic"])
                   or not 0 <= row["aic"] <= 1 for i, row in enumerate(history, 1))
            or type(epoch) is not int or not 1 <= epoch <= 16
            or not isinstance(best, dict)
            or any(type(best.get(key)) not in (int, float) or not math.isfinite(best[key]) or not 0 <= best[key] <= 1
                   for key in ("aic", "threshold", "cls_threshold", "min_area"))
            or any(key in best for key in ("threshold_expert0", "threshold_expert1"))
            or max(history, key=lambda row: row["aic"])["epoch"] != epoch
            or history[epoch - 1]["aic"] != best["aic"]):
        raise ValueError("ROI parent requires complete adjacent history1..16 and its actual best validation EMA")
    state, target = checkpoint.get("ema"), model.state_dict()
    if not isinstance(state, dict) or not state or set(state) != set(target):
        raise ValueError("ROI transfer requires EMA with exactly the target state keys")
    bias_heads = {f"net.encoder.model.stages_{stage}.blocks.{block}.attn_{kind}.attn.rel_pos.relative_position_bias_table": heads
                  for stage, (depth, heads) in enumerate(zip((2, 2, 5, 2), (2, 4, 8, 16)))
                  for block in range(depth) for kind in ("block", "grid")}
    if {key for key in state if key.endswith("relative_position_bias_table")} != set(bias_heads):
        raise ValueError("ROI transfer requires exactly the 22 known encoder relative-position tables")
    from timm.layers.pos_embed_rel import resize_rel_pos_bias_table
    transferred = {}
    for key, destination in target.items():
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.is_meta or destination.is_meta
                or value.dtype != destination.dtype or value.layout != destination.layout
                or value.layout != torch.strided or not torch.isfinite(value).all().item()):
            raise ValueError(f"Invalid ROI transfer tensor dtype/layout/finite values: {key}")
        if key in bias_heads:
            heads, window = bias_heads[key], size // 32
            if value.shape != (heads, 35, 35) or destination.shape != (heads, 2 * window - 1, 2 * window - 1):
                raise ValueError(f"ROI bias geometry must be 35x35 to fixed27x27/23x23: {key}")
            # timm1.0.15's TF branch returns flattened heads; its checkpoint filter also restores this shape.
            value = resize_rel_pos_bias_table(value.detach().cpu().clone(), (window, window), destination.shape)
            value = value.reshape(destination.shape)
            if value.dtype != destination.dtype or not torch.isfinite(value).all().item():
                raise ValueError(f"Invalid resized ROI bias: {key}")
        elif value.shape != destination.shape:
            raise ValueError(f"Only ROI relative-position bias shapes may change: {key}")
        transferred[key] = value
    model.load_state_dict(transferred, strict=True)
    return dict(recipe="maxvit576_ema_to_roi", parent_epoch=epoch, parent_epochs=16, source_state="ema",
                source_size=576, target_size=size, resized_bias_tables=22, manifest_sha256=fixed)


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
