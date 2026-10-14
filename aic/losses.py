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

    ``pos_only`` исключает из слагаемого кадры с пустой GT-маской. Сглаживание
    не спасает: при 262 144 пикселях средняя вероятность 1e-4 даёт сумму 26
    пикселей и **dice-лосс 0.96**, тогда как позитив с почти точной маской даёт
    0.05. Негативы — 30% батча, то есть слагаемое почти целиком состояло из
    требования обнулить микрошум, который метрике безразличен: ложной тревогой
    считается площадь от 1% кадра, это 2 621 пиксель. Обнулять негативы и так
    учат BCE и голова классификации кадра.
    """

    def __init__(self, smooth: float = 1.0, pos_only: bool = False):
        super().__init__()
        self.smooth = smooth
        self.pos_only = pos_only

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * target).sum(dims)
        denom = probs.sum(dims) + target.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        if self.pos_only:
            keep = target.sum(dims) > 0
            if not bool(keep.any()):
                return logits.sum() * 0.0
            dice = dice[keep]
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


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Градиент расширения Ловаса для функции ошибок Жаккара."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


class LovaszHingeLoss(nn.Module):
    """Расширение Ловаса для IoU, поэкземплярно.

    Dice-лосс дифференцируем, но оптимизирует сглаженную версию метрики и на
    границе даёт слабый градиент. Расширение Ловаса — выпуклая оболочка ошибки
    Жаккара, точная в вершинах куба, и на практике даёт прибавку именно там,
    где Dice уже вышел на плато. Пустые маски пропускаются: для них ошибка
    Жаккара не определена, за них отвечает классификационная голова.
    """

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = []
        for lg, tg in zip(logits, target):
            lab = (tg.reshape(-1) > 0.5).float()
            if lab.sum() == 0:
                continue
            signs = 2.0 * lab - 1.0
            errors = 1.0 - lg.reshape(-1) * signs
            errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
            grad = _lovasz_grad(lab[perm])
            losses.append(torch.dot(F.relu(errors_sorted), grad))
        if not losses:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()


class SegmentationLoss(nn.Module):
    """Комбинированный лосс: пиксельный BCE/Focal + Dice + классификация кадра."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        cls_weight: float = 0.5,
        use_focal: bool = False,
        lovasz_weight: float = 0.0,
        dice_pos_only: bool = False,
    ):
        super().__init__()
        self.pixel = FocalLoss() if use_focal else nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(pos_only=dice_pos_only)
        self.lovasz = LovaszHingeLoss() if lovasz_weight > 0 else None
        self.cls = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cls_weight = cls_weight
        self.lovasz_weight = lovasz_weight

    def forward(
        self,
        mask_logits: torch.Tensor,
        cls_logits: torch.Tensor | None,
        mask_target: torch.Tensor,
        label_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_pixel = self.pixel(mask_logits, mask_target)
        l_dice = self.dice(mask_logits, mask_target)
        total = self.bce_weight * l_pixel + self.dice_weight * l_dice
        # detach: значения нужны только для логов, граф на них держать не нужно
        parts = {"pixel": l_pixel.detach().item(), "dice": l_dice.detach().item()}

        if self.lovasz is not None:
            l_lov = self.lovasz(mask_logits, mask_target)
            total = total + self.lovasz_weight * l_lov
            parts["lovasz"] = l_lov.detach().item()

        if cls_logits is not None and self.cls_weight > 0:
            l_cls = self.cls(cls_logits.flatten(), label_target.flatten())
            total = total + self.cls_weight * l_cls
            parts["cls"] = l_cls.detach().item()

        parts["total"] = total.detach().item()
        return total, parts
