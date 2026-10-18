"""Loss-функции, согласованные с AIC и мягкими GT-границами."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0, pos_only: bool = True):
        super().__init__()
        self.smooth = smooth
        self.pos_only = pos_only

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dims = (1, 2, 3)
        probs = torch.sigmoid(logits)
        inter = (probs * target).sum(dims)
        denom = probs.sum(dims) + target.sum(dims)
        loss = 1.0 - (2 * inter + self.smooth) / (denom + self.smooth)
        if self.pos_only:
            loss = loss[target.sum(dims) > 0]
        return loss.mean() if loss.numel() else logits.sum() * 0.0


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0,
                 reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        probability = torch.sigmoid(logits)
        p_t = probability * target + (1 - probability) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        loss = alpha_t * (1 - p_t).pow(self.gamma) * bce
        return loss if self.reduction == "none" else loss.mean()


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    positives = gt_sorted.sum()
    if gt_sorted.is_cuda and torch.are_deterministic_algorithms_enabled():
        # Labels are binary; integer prefix sums are exact and deterministic on CUDA.
        positive_prefix = gt_sorted.to(torch.int64).cumsum(0).to(gt_sorted.dtype)
        negative_prefix = (1 - gt_sorted.to(torch.int64)).cumsum(0).to(gt_sorted.dtype)
    else:
        positive_prefix, negative_prefix = gt_sorted.cumsum(0), (1 - gt_sorted).cumsum(0)
    intersection = positives - positive_prefix
    union = positives + negative_prefix
    jaccard = 1.0 - intersection / union.clamp_min(1e-8)
    if len(jaccard) > 1:
        jaccard = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
    return jaccard


class LovaszHingeLoss(nn.Module):
    """Lovász hinge для positive-кадров; оптимизирует бинарный IoU/Dice plateau."""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = []
        for logit, truth in zip(logits, target):
            label = (truth.reshape(-1) > 0.5).float()
            if label.sum() == 0:
                continue
            signs = 2.0 * label - 1.0
            errors, permutation = torch.sort(
                1.0 - logit.reshape(-1) * signs, descending=True
            )
            losses.append(torch.dot(F.relu(errors), _lovasz_grad(label[permutation])))
        return torch.stack(losses).mean() if losses else logits.sum() * 0.0


class SegmentationLoss(nn.Module):
    """Positive segmentation + negative area hinge + image classification.

    AIC не требует нулевой вероятности каждого negative-пикселя: штраф возникает
    только когда бинарная маска занимает >=1% изображения. Поэтому основной
    pixel loss по умолчанию считается только на positive, а negative получают
    гладкий штраф за превышение допустимой средней площади.
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        cls_weight: float = 0.5,
        use_focal: bool = False,
        aux_weight: float = 0.25,
        edge_weight: float = 0.2,
        lovasz_weight: float = 0.5,
        positive_only_mask_loss: bool = True,
        negative_area_weight: float = 0.1,
        negative_area_target: float = 0.005,
        boundary_radius: int = 2,
    ):
        super().__init__()
        self.pixel = (FocalLoss(reduction="none") if use_focal else None)
        self.dice = SoftDiceLoss(pos_only=positive_only_mask_loss)
        self.cls = nn.BCEWithLogitsLoss()
        self.lovasz = LovaszHingeLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cls_weight = cls_weight
        self.aux_weight = aux_weight
        self.edge_weight = edge_weight
        self.lovasz_weight = lovasz_weight
        self.positive_only_mask_loss = positive_only_mask_loss
        self.negative_area_weight = negative_area_weight
        self.negative_area_target = negative_area_target
        self.boundary_radius = boundary_radius

    def _pixel_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raw = (self.pixel(logits, target) if self.pixel is not None else
               F.binary_cross_entropy_with_logits(logits, target, reduction="none"))
        per_image = raw.mean(dim=(1, 2, 3))
        if self.positive_only_mask_loss:
            per_image = per_image[target.sum(dim=(1, 2, 3)) > 0]
        return per_image.mean() if per_image.numel() else logits.sum() * 0.0

    def _boundary_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        positive_images = target.sum(dim=(1, 2, 3)) > 0
        if not bool(positive_images.any()):
            return logits.sum() * 0.0
        logits = logits[positive_images]
        target = target[positive_images]
        kernel = 2 * self.boundary_radius + 1
        hard = (target > 0.5).float()
        dilated = F.max_pool2d(hard, kernel, stride=1, padding=self.boundary_radius)
        eroded = -F.max_pool2d(-hard, kernel, stride=1, padding=self.boundary_radius)
        boundary = (dilated - eroded).clamp(0, 1)
        positives = boundary.sum()
        negatives = boundary.numel() - positives
        pos_weight = (negatives / positives.clamp_min(1)).clamp(1, 20)
        bce = F.binary_cross_entropy_with_logits(
            logits, boundary, pos_weight=pos_weight
        )
        dice = SoftDiceLoss(pos_only=True)(logits, boundary)
        return bce + dice

    def forward(
        self,
        mask_logits: torch.Tensor,
        cls_logits: torch.Tensor | None,
        mask_target: torch.Tensor,
        label_target: torch.Tensor,
        aux_logits: list[torch.Tensor] | None = None,
        edge_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_pixel = self._pixel_loss(mask_logits, mask_target)
        l_dice = self.dice(mask_logits, mask_target)
        total = self.bce_weight * l_pixel + self.dice_weight * l_dice
        parts = {"pixel": l_pixel.detach().item(), "dice": l_dice.detach().item()}

        if self.lovasz_weight > 0:
            l_lovasz = self.lovasz(mask_logits, mask_target)
            total = total + self.lovasz_weight * l_lovasz
            parts["lovasz"] = l_lovasz.detach().item()

        negative = label_target.flatten() < 0.5
        if self.negative_area_weight > 0 and bool(negative.any()):
            mean_probability = torch.sigmoid(mask_logits[negative]).mean(dim=(1, 2, 3))
            l_area = F.relu(mean_probability - self.negative_area_target).mean()
            total = total + self.negative_area_weight * l_area
            parts["negative_area"] = l_area.detach().item()

        if cls_logits is not None and self.cls_weight > 0:
            l_cls = self.cls(cls_logits.flatten(), label_target.flatten())
            total = total + self.cls_weight * l_cls
            parts["cls"] = l_cls.detach().item()

        if aux_logits and self.aux_weight > 0:
            stage_weights = (0.15, 0.35, 0.55, 1.0)[-len(aux_logits):]
            weighted = mask_logits.new_zeros(())
            for logits, weight in zip(aux_logits, stage_weights):
                target = F.interpolate(mask_target, size=logits.shape[-2:],
                                       mode="bilinear", align_corners=False)
                weighted = weighted + weight * (
                    self._pixel_loss(logits, target) + self.dice(logits, target)
                )
            l_aux = weighted / sum(stage_weights)
            total = total + self.aux_weight * l_aux
            parts["aux"] = l_aux.detach().item()

        if edge_logits is not None and self.edge_weight > 0:
            l_edge = self._boundary_loss(edge_logits, mask_target)
            total = total + self.edge_weight * l_edge
            parts["edge"] = l_edge.detach().item()

        parts["total"] = total.detach().item()
        return total, parts
