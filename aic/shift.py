"""Integer alignment for consistency between two native views of the same pixels."""

from __future__ import annotations

import torch


def shift_consistency_loss(first: torch.Tensor, second: torch.Tensor,
                           shifts: torch.Tensor, halo: int = 16) -> torch.Tensor:
    """Mean per-pair probability L1; second's native origin is first's origin + (dy, dx)."""
    if first.ndim != 4 or first.shape != second.shape or first.shape[1] != 1:
        raise ValueError("shift consistency requires matching Bx1xHxW mask logits")
    if shifts.shape != (first.shape[0], 2) or shifts.dtype not in (torch.int32, torch.int64):
        raise ValueError("shift metadata must be integer Bx2 (dy, dx)")
    if type(halo) is not int or halo < 0:
        raise ValueError("shift consistency halo must be a nonnegative integer")
    height, width = first.shape[-2:]
    a, b = first.float().sigmoid(), second.float().sigmoid()
    losses = []
    for index, (dy, dx) in enumerate(shifts.tolist()):
        y0, y1 = max(halo, dy + halo), min(height - halo, dy + height - halo)
        x0, x1 = max(halo, dx + halo), min(width - halo, dx + width - halo)
        if y1 <= y0 or x1 <= x0:
            raise ValueError("shift and halo leave no common interior pixels")
        losses.append((a[index, :, y0:y1, x0:x1]
                       - b[index, :, y0 - dy:y1 - dy, x0 - dx:x1 - dx]).abs().mean())
    return torch.stack(losses).mean()
