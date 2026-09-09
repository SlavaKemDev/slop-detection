"""Losses and proxy targets for the v7 scout router."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from aic.losses import SegmentationLoss
from .model import ScoutOutput


AREA_BOUNDARIES = (0.0, 0.01, 0.03)


def area_classes(mask: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Return clean / <1% / 1-3% / >=3% classes after augmentation."""
    area = mask.float().mean(dim=(1, 2, 3))
    result = torch.zeros_like(label, dtype=torch.long)
    positive = label.flatten() >= 0.5
    result[positive & (area < 0.01)] = 1
    result[positive & (area >= 0.01) & (area < 0.03)] = 2
    result[positive & (area >= 0.03)] = 3
    return result


class ScoutLoss:
    def __init__(
        self,
        segmentation: SegmentationLoss,
        fake_weight: float = 0.5,
        area_weight: float = 0.2,
        confidence_weight: float = 0.1,
        route_weight: float = 0.5,
        route_area: float = 0.03,
    ) -> None:
        self.segmentation = segmentation
        self.fake_weight = fake_weight
        self.area_weight = area_weight
        self.confidence_weight = confidence_weight
        self.route_weight = route_weight
        self.route_area = route_area

    def __call__(
        self, output: ScoutOutput, mask: torch.Tensor, label: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        base, parts = self.segmentation(
            output.mask_logits, None, mask, label,
            output.aux_logits, output.edge_logits,
        )
        flat_label = label.flatten()
        fake = F.binary_cross_entropy_with_logits(output.fake_logits.flatten(), flat_label)
        classes = area_classes(mask, flat_label)
        # Inverse-sqrt priors are stable while still protecting the rare <1% bucket.
        counts = torch.bincount(classes, minlength=output.area_logits.shape[1]).float()
        class_weights = counts.sum().sqrt() / counts.clamp_min(1).sqrt()
        class_weights = class_weights / class_weights.mean()
        area = F.cross_entropy(output.area_logits, classes, weight=class_weights)

        probability = torch.sigmoid(output.mask_logits).detach()
        truth = (mask >= 0.5).float()
        confidence_target = truth * probability + (1.0 - truth) * (1.0 - probability)
        confidence = F.mse_loss(torch.sigmoid(output.confidence_logits), confidence_target)

        mask_area = mask.float().mean(dim=(1, 2, 3))
        route_target = ((flat_label >= 0.5) & (mask_area < self.route_area)).long()
        route = F.cross_entropy(output.route_logits, route_target)
        total = (
            base + self.fake_weight * fake + self.area_weight * area
            + self.confidence_weight * confidence + self.route_weight * route
        )
        metrics = {
            **parts,
            "fake": float(fake.detach()),
            "area": float(area.detach()),
            "confidence": float(confidence.detach()),
            "route_proxy": float(route.detach()),
            "route_small_share": float((output.route_logits.argmax(1) == 1).float().mean().detach()),
            "total": float(total.detach()),
        }
        return total, metrics
