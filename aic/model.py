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


class ManipulationSegmenter(nn.Module):
    """Сегментатор с дополнительной головой «есть ли правка на кадре»."""

    def __init__(
        self,
        encoder: str = "timm-efficientnet-b4",
        decoder: str = "unet",
        encoder_weights: str | None = "imagenet",
        use_forensic_stem: bool = True,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
    ):
        super().__init__()
        aux_params = {"classes": 1, "dropout": 0.2, "pooling": "avg"}
        common = dict(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            aux_params=aux_params,
        )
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

        self.stem = ForensicStem() if use_forensic_stem else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.stem is not None:
            x = self.stem(x)
        mask_logits, cls_logits = self.net(x)
        return mask_logits, cls_logits


def build_model(**kwargs) -> ManipulationSegmenter:
    return ManipulationSegmenter(**kwargs)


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
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])
