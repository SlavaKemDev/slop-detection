"""One fixed RGB-only coarse/full-frame plus fine/native-crop inference policy."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .data import IMAGENET_MEAN, IMAGENET_STD

ROI_POLICY = {"type": "coarse_maxmass_replace", "version": 1,
              "coarse_size": 448, "fine_size": 640, "window_size": 640}


def validate_roi_policy(policy) -> bool:
    if policy is None:
        return False
    if (type(policy) is not dict or policy.keys() != ROI_POLICY.keys()
            or any(type(policy[key]) is not type(value) or policy[key] != value
                   for key, value in ROI_POLICY.items())):
        raise ValueError("Unknown ROI policy; only fixed coarse448/fine640/maxmass replacement is supported")
    return True


def roi_enabled(saved: dict) -> bool:
    if not validate_roi_policy(saved.get("roi_policy")):
        return False
    expected = {"encoder": "timm-efficientnet-b4", "decoder": "unet", "size": 768,
                "no_forensic_stem": False, "num_experts": 1,
                "encoder_normalization": False, "forensic_fusion": False}
    actual = {key: saved.get(key, default) if key in ("num_experts", "encoder_normalization", "forensic_fusion")
              else saved.get(key) for key, default in expected.items()}
    widths = saved.get("decoder_channels", (256, 128, 64, 32, 16))
    if (any(type(actual[key]) is not type(value) or actual[key] != value for key, value in expected.items())
            or not isinstance(widths, (tuple, list)) or tuple(widths) != (256, 128, 64, 32, 16)
            or any(type(width) is not int for width in widths)):
        raise ValueError("Unsupported ROI checkpoint: require legacy single-head B4@768/full-width UNet")
    return True


def select_roi_window(prob: np.ndarray) -> tuple[int, int, int, int]:
    """Maximum summed native coarse probability; row-major first window wins ties."""
    if (not isinstance(prob, np.ndarray) or prob.ndim != 2 or not prob.size
            or not np.issubdtype(prob.dtype, np.floating) or not np.isfinite(prob).all()):
        raise ValueError("ROI selection requires a nonempty finite 2D probability array")
    height, width = prob.shape
    h, w = min(height, 640), min(width, 640)
    integral = cv2.integral(prob, sdepth=cv2.CV_64F)
    sums = integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
    top, left = np.unravel_index(sums.argmax(), sums.shape)
    return int(top), int(left), h, w


@torch.no_grad()
def infer_native_roi(model, rgb: np.ndarray, device: str, amp_dtype: torch.dtype,
                     channels_last: bool) -> tuple[np.ndarray, float]:
    """Exactly two model calls; retain coarse probabilities outside one native crop."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("ROI inference requires a nonempty native uint8 RGB image")
    model.eval()

    def forward(image, size):
        resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        if channels_last:
            tensor = tensor.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=str(device).split(":")[0], dtype=amp_dtype,
                            enabled=str(device).startswith("cuda")):
            logits, cls = model(tensor)
        logits, cls = logits.float(), cls.float()
        if not torch.isfinite(logits).all() or not torch.isfinite(cls).all():
            raise ValueError("Non-finite ROI model mask/class output")
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
        native = cv2.resize(probability, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        cls_prob = float(torch.sigmoid(cls.flatten())[0].item())
        if not np.isfinite(native).all() or not np.isfinite(cls_prob):
            raise ValueError("Non-finite ROI native probability/class output")
        return native, cls_prob

    coarse, cls_prob = forward(rgb, 448)
    top, left, h, w = select_roi_window(coarse)
    fine, _ = forward(rgb[top:top+h, left:left+w], 640)
    coarse[top:top+h, left:left+w] = fine
    return coarse, cls_prob
