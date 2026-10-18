"""Native bilinear forward with a deterministic separable-matmul backward."""

from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=32)
def _linear_weights(source: int, target: int, device: torch.device,
                    dtype: torch.dtype) -> torch.Tensor:
    coordinate = (torch.arange(target, device=device, dtype=dtype) + 0.5) * (source / target) - 0.5
    lower = coordinate.floor()
    fraction = (coordinate - lower)[:, None]
    source_index = torch.arange(source, device=device)[None, :]
    # Both clamped neighbors can coincide at a border; addition avoids an atomic scatter.
    return ((source_index == lower.clamp(0, source - 1)[:, None]).to(dtype) * (1 - fraction)
            + (source_index == (lower + 1).clamp(0, source - 1)[:, None]).to(dtype) * fraction)


class _Bilinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, size):
        ctx.input_size = image.shape[-2:]
        ctx.input_dtype = image.dtype
        return F.interpolate(image, size=size, mode="bilinear", align_corners=False)

    @staticmethod
    def backward(ctx, gradient):
        height, width = ctx.input_size
        dtype = torch.float64 if ctx.input_dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=gradient.device.type, enabled=False):
            wy = _linear_weights(height, gradient.shape[-2], gradient.device, dtype)
            wx = _linear_weights(width, gradient.shape[-1], gradient.device, dtype)
            result = wy.transpose(0, 1) @ gradient.to(dtype) @ wx
        return result.to(ctx.input_dtype), None


def interpolate_bilinear(image: torch.Tensor, size: tuple[int, int] | int) -> torch.Tensor:
    """Match F.interpolate(mode='bilinear', align_corners=False), without CUDA atomic gradients.

    CUDA callers must configure deterministic cuBLAS and disable TF32 before training.
    This changes no parameters or forward values; accumulation order in backward differs.
    """
    if image.ndim != 4 or not image.is_floating_point():
        raise ValueError("bilinear interpolation requires a floating BxCxHxW tensor")
    if isinstance(size, int):
        size = (size, size)
    if len(size) != 2 or any(type(value) is not int or value <= 0 for value in size):
        raise ValueError("bilinear output size must contain two positive integers")
    return _Bilinear.apply(image, tuple(size))
