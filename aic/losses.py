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

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * target).sum(dims)
        denom = probs.sum(dims) + target.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """Focal BCE — смещает внимание на трудные пиксели, обычно на границе правки."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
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
        aux_weight: float = 0.25,
        edge_weight: float = 0.2,
    ):
        super().__init__()
        self.pixel = FocalLoss() if use_focal else nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss()
        self.cls = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cls_weight = cls_weight
        self.aux_weight = aux_weight
        self.edge_weight = edge_weight

    def forward(
        self,
        mask_logits: torch.Tensor,
        cls_logits: torch.Tensor | None,
        mask_target: torch.Tensor,
        label_target: torch.Tensor,
        aux_logits: list[torch.Tensor] | None = None,
        edge_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_pixel = self.pixel(mask_logits, mask_target)
        l_dice = self.dice(mask_logits, mask_target)
        total = self.bce_weight * l_pixel + self.dice_weight * l_dice
        # detach: значения нужны только для логов, граф на них держать не нужно
        parts = {"pixel": l_pixel.detach().item(), "dice": l_dice.detach().item()}

        if cls_logits is not None and self.cls_weight > 0:
            l_cls = self.cls(cls_logits.flatten(), label_target.flatten())
            total = total + self.cls_weight * l_cls
            parts["cls"] = l_cls.detach().item()

        if aux_logits and self.aux_weight > 0:
            # Больший вес у более глубоких/детальных decoder stages.
            stage_weights = (0.15, 0.35, 0.55, 1.0)[-len(aux_logits):]
            weighted = mask_logits.new_zeros(())
            weight_sum = 0.0
            for logits, weight in zip(aux_logits, stage_weights):
                target = F.interpolate(mask_target, size=logits.shape[-2:], mode="nearest")
                weighted = weighted + weight * (
                    self.pixel(logits, target) + self.dice(logits, target)
                )
                weight_sum += weight
            l_aux = weighted / max(weight_sum, 1e-8)
            total = total + self.aux_weight * l_aux
            parts["aux"] = l_aux.detach().item()

        if edge_logits is not None and self.edge_weight > 0:
            target = mask_target
            dilated = F.max_pool2d(target, kernel_size=3, stride=1, padding=1)
            eroded = -F.max_pool2d(-target, kernel_size=3, stride=1, padding=1)
            edge_target = (dilated - eroded).clamp_(0, 1)
            l_edge = FocalLoss(alpha=0.9, gamma=2.0)(edge_logits, edge_target)
            total = total + self.edge_weight * l_edge
            parts["edge"] = l_edge.detach().item()

        parts["total"] = total.detach().item()
        return total, parts
