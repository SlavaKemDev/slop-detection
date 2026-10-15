import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from aic.engine import EPS, ValStats
from scripts.audit_validation_inference import audit_cases


class NativePair(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return dict(image=torch.full((3, 2, 2), float(index)),
                    mask=torch.full((1, 2, 2), float(index == 0)),
                    label=torch.tensor(float(index == 0)), index=index)

    def _load_image(self, index):
        return np.zeros((3 + index, 5, 3), np.uint8)

    def _load_mask(self, index, shape):
        return np.full(shape, index == 0, np.uint8)


class PixelModel(torch.nn.Module):
    def forward(self, images):
        return (0.5 - images[:, :1]) * 12, torch.zeros(len(images), 1)


class ValidationInferenceAuditTest(unittest.TestCase):
    def test_opt_in_small_mask_gate_matches_metrics_and_exported_rows(self):
        val = pd.DataFrame(dict(img_path=["edited.png", "clean.png"], group=["scene", "scene"],
                                source=["ps", "stage2_src"], label=[1, 0], kind=["stage2_pos", "src_neg"]))
        stats = ValStats(np.array([.95]), np.array([[.8], [0.]]), np.full((2, 1), .005),
                         np.array([1, 0]), np.array([.1, .1]))
        expected = 2 * .8 / (1 + .8)
        best = dict(threshold=.95, cls_threshold=.9, min_area=0, aic=expected)
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch("scripts.audit_validation_inference.collect_val_stats", return_value=stats):
            report = audit_cases(PixelModel(), NativePair(), val, "cpu", best, temporary, keep_small_masks=True)
            self.assertEqual(report["results"][0]["aic"], expected)
            self.assertEqual(report["results"][0]["fpr_neg"], 0.)
            rows = pd.read_csv(Path(temporary) / "b1_det0.csv")
            np.testing.assert_array_equal(rows["dice"], [.8, 0.])
            np.testing.assert_array_equal(rows["area"], [.005, .005])

    def test_fixed_native_score_order_exports_and_early_skip(self):
        val = pd.DataFrame(dict(img_path=["edited.png", "clean.png"], group=["scene", "scene"],
                                source=["ps", "stage2_src"], label=[1, 0], kind=["stage2_pos", "src_neg"]))
        expected_dice = 30 / (30 + EPS)
        expected_aic = 2 * expected_dice / (expected_dice + 1)
        best = dict(threshold=.95, cls_threshold=0, min_area=0, aic=expected_aic)
        old_deterministic, old_benchmark = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            report = audit_cases(PixelModel(), NativePair(), val, "cpu", best, out)
            self.assertEqual(report["evaluated_images"], 2)
            self.assertEqual(report["skipped_cases"], ["b8_det1", "b1_det1", "b8_det0"])
            metrics = report["results"][0]
            self.assertAlmostEqual(metrics["aic"], expected_aic)
            self.assertEqual(metrics["fpr_neg"], 0)
            rows = pd.read_csv(out / "b1_det0.csv")
            self.assertEqual(rows["img_path"].tolist(), val["img_path"].tolist())
            self.assertEqual(rows["group"].tolist(), ["scene", "scene"])
            np.testing.assert_allclose(rows["dice"], [expected_dice, 0])
            np.testing.assert_array_equal(rows["area"].to_numpy(), [1, 0])
            with np.load(out / "b1_det0.npz", allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["img_path"], val["img_path"].to_numpy())
                np.testing.assert_equal(arrays["label"], [1, 0])
                np.testing.assert_equal(arrays["area"], [1, 0])
        self.assertEqual(torch.backends.cudnn.deterministic, old_deterministic)
        self.assertEqual(torch.backends.cudnn.benchmark, old_benchmark)
        with tempfile.TemporaryDirectory() as temporary:
            report = audit_cases(PixelModel(), NativePair(), val, "cpu", {**best, "aic": 0}, temporary)
        self.assertEqual([r["case"] for r in report["results"]], ["b1_det0", "b8_det1", "b1_det1", "b8_det0"])
        self.assertEqual(report["evaluated_images"], 8)
        self.assertEqual(report["skipped_cases"], [])
        for record in report["results"]:
            self.assertEqual(record["paired_difference_from_b1_det0"]["dice_max_abs"], 0)
            self.assertEqual(record["paired_difference_from_b1_det0"]["clean_false_alarm_flips"], 0)


if __name__ == "__main__":
    unittest.main()
