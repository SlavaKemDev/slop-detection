"""Frozen competition policy and integer-shift diagnostics on allowed validation data."""
from __future__ import annotations

import copy

import cv2
import numpy as np
import torch

from .data import encoder_preprocessing
from .roi import GraphedSegmenter, _run, load_segmenter, mask_from, roi_predict


def _inference_graph(model, size):
    model.eval().to(memory_format=torch.channels_last)
    # Training disables SDP attention globally; the frozen submission used timm's default path.
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = True
    return GraphedSegmenter(model, size)


def score_masks(dice, false_alarms):
    d = float(np.mean(dice)) if dice else 0.0
    f = float(np.mean(false_alarms)) if false_alarms else 0.0
    return {"roi_aic": 2 * d * (1 - f) / (d + 1 - f + 1e-12),
            "roi_dice": d, "roi_fpr": f}


class RoiShiftValidation:
    def __init__(self, checkpoint_a, index, images, masks, device):
        self.a, self.size_a, flops, args = load_segmenter(checkpoint_a, device)
        self.a = _inference_graph(self.a, self.size_a)
        self.interpolation = encoder_preprocessing(args["encoder"])["interpolation"]
        self.index = index[index["stage"] == "stage2"].reset_index(drop=True)
        if self.index.empty or self.index["label"].nunique() != 2:
            raise ValueError("ROI validation requires stage2 positives and negatives")
        # Fixed stratified subset; no example from the competition test or user uploads.
        self.shift_rows = set()
        for label in (0, 1):
            rows = self.index[self.index["label"] == label]
            self.shift_rows.update(rows.sample(min(32, len(rows)), random_state=42).index)
        self.images, self.masks = images, masks
        print(f"Frozen A: {self.size_a}px, {flops:.4f} GFLOPs; ROI val={len(self.index)}", flush=True)

    @torch.no_grad()
    def __call__(self, b):
        b = _inference_graph(copy.deepcopy(b), 384)
        dice, false_alarms, shift_mae, shift_dice = [], [], [], []
        positive_area, shift_empty = [], []
        for i, row in enumerate(self.index.itertuples(index=False)):
            image = cv2.imdecode(np.frombuffer(self.images.read(row.img_path), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot decode validation image: {row.img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = image.shape[:2]
            truth = np.zeros((h, w), dtype=bool)
            if row.label:
                mask = cv2.imdecode(np.frombuffer(self.masks.read(row.mask_path), np.uint8), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"cannot decode validation mask: {row.mask_path}")
                truth = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 128
            _, probability, _, _, covered = roi_predict(
                image, self.a, self.size_a, [(b, 384)], self.interpolation)
            if not np.isfinite(probability).all():
                raise FloatingPointError(f"nonfinite ROI prediction: {row.img_path}")
            prediction = mask_from(probability, covered, .65, .55)
            if row.label:
                dice.append(2 * np.count_nonzero(prediction & truth) /
                            (prediction.sum() + truth.sum() + 1e-6))
                positive_area.append(float(prediction.mean()))
            else:
                false_alarms.append(prediction.mean() >= .01)
            if i in self.shift_rows and covered.any():
                yy, xx = np.nonzero(covered)
                y, x = int(yy.min()), int(xx.min())
                p, _ = _run(b, np.ascontiguousarray(image[y:y + 384, x:x + 384]))
                # Deterministic offsets cover unit shifts and a larger phase change.
                for dy, dx in ((0, 1), (1, 0), (-1, -1), (4, -3)):
                    if not (0 <= y + dy <= h - 384 and 0 <= x + dx <= w - 384):
                        continue
                    q, _ = _run(b, np.ascontiguousarray(image[y + dy:y + dy + 384, x + dx:x + dx + 384]))
                    if not (np.isfinite(p).all() and np.isfinite(q).all()):
                        raise FloatingPointError(f"nonfinite shifted prediction: {row.img_path}")
                    y0, y1 = max(16, 16 + dy), min(368, 368 + dy)
                    x0, x1 = max(16, 16 + dx), min(368, 368 + dx)
                    pa = p[y0:y1, x0:x1]
                    pb = q[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
                    shift_mae.append(float(np.abs(pa - pb).mean()))
                    ma, mb = pa >= .65, pb >= .65
                    denominator = int(ma.sum() + mb.sum())
                    shift_empty.append(denominator == 0)
                    if denominator:
                        shift_dice.append(2 * np.count_nonzero(ma & mb) / denominator)
            if i % 500 == 0:
                print(f"ROI validation {i}/{len(self.index)}", flush=True)
        metrics = score_masks(dice, false_alarms)
        metrics.update(shift_mae=float(np.mean(shift_mae)) if shift_mae else None,
                       shift_dice_nonempty=float(np.mean(shift_dice)) if shift_dice else None,
                       shift_both_empty_fraction=float(np.mean(shift_empty)) if shift_empty else None,
                       roi_positive_area=float(np.mean(positive_area)), shift_pairs=len(shift_mae))
        print(f"ROI_SHIFT {metrics}", flush=True)
        return metrics
