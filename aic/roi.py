"""Two-pass ROI inference within the 100 GFLOPs budget.

Pass A sees the whole frame resized to its square input (coarse map + clean/fake score). Pass B sees
one native-resolution crop (no resize) placed where A's probability mass is largest and replaces A's
map inside the crop. Small edits are where resizing destroys evidence; B gets them at native scale.
Validation (work_omp/eval_roi.py) and test inference (aic.predict_roi) call the same functions.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from .model import build_model


def load_segmenter(path: str, device: str = "cuda"):
    """Checkpoint -> (eval model, square RGB input size, strict GFLOPs, saved args)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["args"]
    model = build_model(
        encoder=s["encoder"], decoder=s["decoder"], encoder_weights=None,
        use_forensic_stem=not s["no_forensic_stem"], decoder_channels=tuple(s["decoder_channels"]),
        decoder_attention=None if s.get("no_decoder_attention") else "scse",
        deep_supervision=not s.get("no_deep_supervision", False), img_size=s.get("img_size") or s["size"],
        drop_path_rate=s.get("drop_path", 0.0), forensic_activation=s.get("forensic_activation", "abs"),
        classifier_mode=s.get("classifier_mode", "encoder"),
        mask_evidence_fraction=s.get("mask_evidence_fraction", 0.005),
        input_unshuffle=s.get("input_unshuffle", 1))
    model.load_state_dict(ck["ema"] or ck["model"])
    size = s["size"] * s.get("input_unshuffle", 1)
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model.eval()(torch.rand(1, 3, size, size))
    model = model.to(device).eval().to(memory_format=torch.channels_last)
    return model, size, counter.get_total_flops() / 1e9, s


class GraphedSegmenter(torch.nn.Module):
    """fp16 CUDA-graph replay of a segmenter for one fixed square input size.

    MaxViT at batch 1 is bound by kernel-launch overhead; replaying a captured graph removes it, which is
    what keeps two passes inside the latency budget. Outputs are the graph's static tensors.
    """

    def __init__(self, model: torch.nn.Module, size: int):
        super().__init__()
        self.model = model.half()
        self.static = torch.zeros(1, 3, size, size, device="cuda", dtype=torch.half).contiguous(
            memory_format=torch.channels_last)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):  # cudnn autotune/allocations happen outside the capture
                self.model(self.static)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.outputs = self.model(self.static)

    def forward(self, x: torch.Tensor):
        self.static.copy_(x)
        self.graph.replay()
        return self.outputs


@torch.no_grad()
def _run(model, img: np.ndarray) -> tuple[np.ndarray, float]:
    device = next(model.parameters()).device
    x = torch.from_numpy(img).to(device).permute(2, 0, 1)[None].float().div(255)
    x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        mask_logits, cls_logits = model(x)
    return torch.sigmoid(mask_logits.float())[0, 0].cpu().numpy(), float(torch.sigmoid(cls_logits.float()).item())


def _window_score(small: np.ndarray, k: int, select: str) -> np.ndarray:
    """Score of a k x k window centred at each cell of the 8x-reduced A map."""
    if select == "mass":  # total probability in the window: favours the largest predicted blob
        return cv2.boxFilter(small, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
    if select == "mass2":  # squared probability: confident small blobs beat diffuse large ones
        return cv2.boxFilter(small * small, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
    if select == "peak":  # strongest local response: small confident edits win over large weak ones
        return cv2.GaussianBlur(small, (0, 0), sigmaX=max(1.0, k / 8))
    raise ValueError(f"unknown window selection: {select}")


def roi_predict(img: np.ndarray, model_a, size_a: int, crops, interpolation: int,
                select: str = "mass", fuse: str = "replace", oracle_center: tuple[int, int] | None = None):
    """RGB uint8 HxWx3 -> (A map, ROI map, cls_A, [cls_B per crop], covered), maps at native HxW.

    ``crops`` is a list of (model_b, size_b); windows are taken greedily, each excluding the cells
    already covered, so a second crop looks at the next most suspicious region.
    ``oracle_center`` (validation diagnostics only) places the first crop at a given native (y, x).
    """
    h, w = img.shape[:2]
    pa, cls_a = _run(model_a, cv2.resize(img, (size_a, size_a), interpolation=interpolation))
    pa = cv2.resize(pa, (w, h), interpolation=cv2.INTER_LINEAR)
    roi, cls_b = pa.copy(), []
    covered = np.zeros((h, w), dtype=bool)  # pixels decided by a B crop (own threshold, see mask_from)
    small = cv2.resize(pa, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    for model_b, size_b in crops:
        if min(h, w) < size_b:  # no native crop fits: A only
            continue
        k = size_b // 8
        cy, cx = np.unravel_index(int(_window_score(small, k, select).argmax()), small.shape)
        if oracle_center is not None and not cls_b:
            cy, cx = oracle_center[0] // 8, oracle_center[1] // 8
        y0 = int(np.clip(cy * 8 - size_b // 2, 0, h - size_b))
        x0 = int(np.clip(cx * 8 - size_b // 2, 0, w - size_b))
        pb, cb = _run(model_b, np.ascontiguousarray(img[y0:y0 + size_b, x0:x0 + size_b]))
        pb = cv2.resize(pb, (size_b, size_b), interpolation=cv2.INTER_LINEAR)
        window = roi[y0:y0 + size_b, x0:x0 + size_b]
        if fuse == "replace":
            window[:] = pb
        elif fuse == "max":
            np.maximum(window, pb, out=window)
        elif fuse == "mean":
            window[:] = (pa[y0:y0 + size_b, x0:x0 + size_b] + pb) / 2
        else:
            raise ValueError(f"unknown fusion: {fuse}")
        cls_b.append(cb)
        covered[y0:y0 + size_b, x0:x0 + size_b] = True
        small[y0 // 8:(y0 + size_b) // 8, x0 // 8:(x0 + size_b) // 8] = 0  # next crop looks elsewhere
    return pa, roi, cls_a, cls_b, covered


def mask_from(roi: np.ndarray, covered: np.ndarray, t_in: float, t_out: float) -> np.ndarray:
    """Binary mask: B-checked crops at t_in, the rest of A's map at t_out (t_out > 1 drops it)."""
    return np.where(covered, roi >= t_in, roi >= t_out)


def gate_score(policy: str, cls_a: float, cls_b: list[float]) -> float:
    """Frame-level clean/fake score; B crops vote with their maximum, frames without a crop use A."""
    b = max(cls_b) if cls_b else cls_a
    return {"A": cls_a, "B": b, "AB": max(cls_a, b), "none": 1.0}[policy]
