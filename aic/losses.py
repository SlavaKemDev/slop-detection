"""Функции потерь.

Метрика — гармоническое среднее Dice по positive и (1 - FPR) по negative, поэтому
обучение ведётся по двум головам сразу: пиксельной (Dice отвечает за качество
сегментации) и обзорной классификационной (она гасит ложные срабатывания).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Dice по батчу поэкземплярно.

    Для пустой GT-маски (negative) слагаемое обращается в ноль при пустом
    предсказании благодаря сглаживанию, то есть негативы не ломают лосс.
    """

    def __init__(self, smooth: float = 1.0, pos_only: bool = False):
        super().__init__()
        self.smooth = smooth
        self.pos_only = pos_only

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.pos_only:
            positive = target.sum(dim=(1, 2, 3)) > 0
            if not positive.any():
                return logits.sum() * 0.
            logits, target = logits[positive], target[positive]
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * target).sum(dims)
        denom = probs.sum(dims) + target.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """Focal BCE — смещает внимание на трудные пиксели, обычно на границе правки."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()


class SegmentationLoss(nn.Module):
    """Комбинированный лосс: пиксельный BCE/Focal + Dice + классификация кадра."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        cls_weight: float = 0.5,
        use_focal: bool = False,
        positive_only_dice: bool = False,
        v5_core_loss: bool = False,
    ):
        super().__init__()
        if v5_core_loss and (bce_weight != 1 or dice_weight != 1 or cls_weight != .5 or use_focal):
            raise ValueError("v5_core_loss requires bce_weight=1, dice_weight=1, cls_weight=0.5 and no focal loss")
        self.pixel = FocalLoss() if use_focal else nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(pos_only=positive_only_dice or v5_core_loss)
        self.cls = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cls_weight = cls_weight
        self.v5_core_loss = v5_core_loss
        self.lovasz = None
        if v5_core_loss:
            from segmentation_models_pytorch.losses import LovaszLoss
            self.lovasz = LovaszLoss(mode="binary", per_image=True, from_logits=True)

    def forward(
        self,
        mask_logits: torch.Tensor,
        cls_logits: torch.Tensor | None,
        mask_target: torch.Tensor,
        label_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self.v5_core_loss:
            positive = mask_target.sum((1, 2, 3)) > 0
            l_pixel = (F.binary_cross_entropy_with_logits(mask_logits[positive], mask_target[positive],
                       reduction="none").mean((1, 2, 3)).mean() if positive.any() else mask_logits.sum() * 0.)
        else:
            l_pixel = self.pixel(mask_logits, mask_target)
        l_dice = self.dice(mask_logits, mask_target)
        total = self.bce_weight * l_pixel + self.dice_weight * l_dice
        # detach: значения нужны только для логов, граф на них держать не нужно
        parts = {"pixel": l_pixel.detach().item(), "dice": l_dice.detach().item()}

        if self.v5_core_loss:
            hard_target = (mask_target > .5).float()
            hard_positive = hard_target.sum((1, 2, 3)) > 0
            l_lovasz = (self.lovasz(mask_logits[hard_positive].float(), hard_target[hard_positive])
                        if hard_positive.any() else mask_logits.sum() * 0.)
            negative = label_target.flatten() < .5
            l_neg_area = (F.relu(mask_logits[negative].sigmoid().mean((1, 2, 3)) - .005).mean()
                          if negative.any() else mask_logits.sum() * 0.)
            total = total + .5 * l_lovasz + .1 * l_neg_area
            parts.update(lovasz=l_lovasz.detach().item(), neg_area=l_neg_area.detach().item())

        if cls_logits is not None and self.cls_weight > 0:
            l_cls = self.cls(cls_logits.flatten(), label_target.flatten())
            total = total + self.cls_weight * l_cls
            parts["cls"] = l_cls.detach().item()

        parts["total"] = total.detach().item()
        return total, parts
