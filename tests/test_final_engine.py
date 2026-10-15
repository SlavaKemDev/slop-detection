import unittest
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from aic.data import DatasetConfig, ManipulationDataset, make_balanced_sampler
from aic.engine import EPS, collect_val_stats, train_one_epoch
from aic.losses import SegmentationLoss


class NativeFixture(Dataset):
    def __init__(self):
        self.originals = [np.zeros((5, 7, 3), np.uint8), np.zeros((7, 3, 3), np.uint8)]
        self.masks = [np.array([[0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1]], np.uint8),
                      np.zeros((7, 3), np.uint8)]

    def __len__(self):
        return 2

    def __getitem__(self, idx):
        return dict(image=torch.zeros(3, 2, 2), mask=torch.zeros(1, 2, 2),
                    label=torch.tensor(float(idx == 0)), index=idx)

    def _load_image(self, idx):
        return self.originals[idx]

    def _load_mask(self, idx, shape):
        return self.masks[idx]


class FixedLogits(torch.nn.Module):
    def forward(self, images):
        logits = torch.tensor([[-2.0, 2.0], [1.0, -1.0]])
        return logits[None, None].expand(len(images), 1, 2, 2), torch.zeros(len(images), 1)


class RoutedFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 2
        self.router = torch.nn.Linear(3, 2)
        self.heads = torch.nn.Parameter(torch.zeros(2))
        self.routes = None

    def forward(self, images, expert_index=None, return_router=False):
        self.routes = expert_index.detach().clone()
        masks = self.heads[expert_index][:, None, None, None].expand(-1, 1, 2, 2)
        labels = self.heads.mean().expand(len(images), 1)
        router = self.router(images.mean((2, 3)))
        return masks, labels, router


class FinalEngineTest(unittest.TestCase):
    def test_training_labels_follow_final_mask_but_validation_keeps_native_label(self):
        index = pd.DataFrame([dict(img_path="image.png", mask_path="mask.png",
                                   label=1, recompress=0, expert=1)])
        image = np.zeros((8, 8, 3), np.uint8)
        tiny_mask = np.zeros((8, 8), np.uint8)
        tiny_mask[7, 7] = 1  # Nearest resize to 2x2 drops this pixel.
        for train, remove_by_augmentation in [(True, False), (True, True), (False, False)]:
            with self.subTest(train=train, remove_by_augmentation=remove_by_augmentation):
                dataset = ManipulationDataset(index, object(), config=DatasetConfig(size=2, train=train))
                def augment(image, mask):
                    return dict(image=image, mask=np.zeros_like(mask) if remove_by_augmentation else mask)
                dataset.augs = augment
                mask = np.ones((8, 8), np.uint8) if remove_by_augmentation else tiny_mask
                with mock.patch.object(dataset, "_load_image", return_value=image), mock.patch.object(
                    dataset, "_load_mask", return_value=mask
                ):
                    sample = dataset[0]
                self.assertEqual(sample["mask"].sum().item(), 0)
                self.assertEqual(sample["label"].item(), 0 if train else 1)
                self.assertEqual(sample["expert"].item(), -1 if train else 1)
                if train:
                    self.assertEqual(set(sample), {"image", "mask", "label", "expert", "index"})
                else:
                    self.assertEqual(sample["native_hw"].dtype, torch.int64)
                    self.assertEqual(sample["native_hw"].tolist(), [8, 8])

    def test_stage_and_label_sampler_has_requested_expected_fractions(self):
        index = pd.DataFrame(dict(stage=["stage1"] * 7 + ["stage2"] * 5,
                                  label=[1] * 5 + [0] * 2 + [1] * 2 + [0] * 3))
        sampler = make_balanced_sampler(index, neg_fraction=0.3, stage2_fraction=0.75)
        weights = sampler.weights.numpy()
        np.testing.assert_allclose(weights.sum(), 1.0)
        for stage, label, expected in [("stage1", 1, 0.175), ("stage1", 0, 0.075),
                                       ("stage2", 1, 0.525), ("stage2", 0, 0.225)]:
            selected = index["stage"].eq(stage) & index["label"].eq(label)
            self.assertAlmostEqual(weights[selected].sum(), expected)
        with self.assertRaisesRegex(ValueError, "missing sampling stratum"):
            missing_stage1_clean = ~((index["stage"] == "stage1") & (index["label"] == 0))
            make_balanced_sampler(index[missing_stage1_clean], stage2_fraction=0.75)

    def test_official_negative_balance_changes_only_stage1_clean_weights_and_default_is_legacy(self):
        index = pd.DataFrame(dict(stage=["stage1"] * 6 + ["stage2"] * 4,
                                  label=[1, 1, 0, 0, 0, 0, 1, 1, 0, 0],
                                  kind=["stage1_pos", "stage1_pos", "stage1_neg", "src_neg", "src_neg", "src_neg",
                                        "stage2_pos", "stage2_pos", "src_neg", "src_neg"]))
        legacy = make_balanced_sampler(index, stage2_fraction=0.75, num_samples=30)
        explicit_none = make_balanced_sampler(index, stage2_fraction=0.75, num_samples=30,
                                             stage1_official_neg_fraction=None)
        expected = torch.tensor([0.25 * 0.7 / 2] * 2 + [0.25 * 0.3 / 4] * 4
                                + [0.75 * 0.7 / 2] * 2 + [0.75 * 0.3 / 2] * 2, dtype=torch.double)
        self.assertTrue(torch.equal(legacy.weights, expected))
        self.assertTrue(torch.equal(legacy.weights, explicit_none.weights))
        self.assertEqual(list(legacy), list(explicit_none))
        balanced = make_balanced_sampler(index, stage2_fraction=0.75, stage1_official_neg_fraction=0.5)
        weights = balanced.weights.numpy()
        self.assertAlmostEqual(weights.sum(), 1.0)
        for selected, mass in [(index["kind"].eq("stage1_neg"), .0375),
                               (index["stage"].eq("stage1") & index["kind"].eq("src_neg"), .0375),
                               (index["stage"].eq("stage2") & index["label"].eq(0), .225),
                               (index["stage"].eq("stage1") & index["label"].eq(1), .175),
                               (index["stage"].eq("stage2") & index["label"].eq(1), .525)]:
            self.assertAlmostEqual(weights[selected].sum(), mass)
        unchanged = index["stage"].eq("stage2") | index["label"].eq(1)
        self.assertTrue(torch.equal(balanced.weights[unchanged], explicit_none.weights[unchanged]))

    def test_official_negative_balance_rejects_missing_subgroups_and_metadata(self):
        index = pd.DataFrame(dict(stage=["stage1", "stage1", "stage1", "stage2", "stage2"],
                                  label=[1, 0, 0, 1, 0],
                                  kind=["stage1_pos", "stage1_neg", "src_neg", "stage2_pos", "src_neg"]))
        for removed in (1, 2):
            with self.subTest(removed=removed), self.assertRaisesRegex(ValueError, "missing stage1 negative subgroup"):
                make_balanced_sampler(index.drop(removed), stage2_fraction=.75, stage1_official_neg_fraction=.5)
        with self.assertRaisesRegex(ValueError, "positive and negative sampling strata"):
            make_balanced_sampler(index[index["label"].eq(0)], stage2_fraction=.75, stage1_official_neg_fraction=.5)
        with self.assertRaisesRegex(ValueError, "requires stage-balanced sampling"):
            make_balanced_sampler(index, stage1_official_neg_fraction=.5)
        with self.assertRaisesRegex(ValueError, "unknown stage1 negative kind"):
            malformed = index.copy()
            malformed.loc[len(malformed)] = ["stage1", 0, "unknown_clean"]
            make_balanced_sampler(malformed, stage2_fraction=.75, stage1_official_neg_fraction=.5)

    def test_native_metrics_match_submission_resize_then_threshold(self):
        dataset = NativeFixture()
        thresholds = np.array([0.3, 0.5, 0.7])
        stats = collect_val_stats(FixedLogits(), DataLoader(dataset, batch_size=2),
                                  "cpu", thresholds, native_masks=True)
        probs = torch.sigmoid(torch.tensor([[-2.0, 2.0], [1.0, -1.0]])).numpy()
        expected_dice, expected_area = [], []
        for image, mask in zip(dataset.originals, dataset.masks):
            h, w = image.shape[:2]
            gt = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            resized = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR)
            predictions = [resized >= threshold for threshold in thresholds]
            expected_dice.append([2 * (pred & gt).sum() / (pred.sum() + gt.sum() + EPS)
                                  for pred in predictions])
            expected_area.append([pred.mean() for pred in predictions])
        np.testing.assert_allclose(stats.dice, expected_dice)
        np.testing.assert_allclose(stats.area, expected_area)
        np.testing.assert_equal(stats.label, [1.0, 0.0])

    def test_cached_native_geometry_avoids_rgb_reload_and_preserves_exact_metrics(self):
        class CachedNativeFixture(NativeFixture):
            def __getitem__(self, idx):
                sample = super().__getitem__(idx)
                sample["native_hw"] = torch.tensor(self.originals[idx].shape[:2], dtype=torch.int64)
                return sample

            def _load_image(self, idx):
                raise AssertionError("Cached native geometry must avoid the second RGB decode")

        thresholds = np.array([.3, .5, .7])
        legacy = collect_val_stats(FixedLogits(), DataLoader(NativeFixture(), batch_size=2),
                                   "cpu", thresholds, native_masks=True)
        cached = collect_val_stats(FixedLogits(), DataLoader(CachedNativeFixture(), batch_size=2),
                                   "cpu", thresholds, native_masks=True)
        for name in ("thresholds", "dice", "area", "label", "cls_prob"):
            np.testing.assert_array_equal(getattr(cached, name), getattr(legacy, name))
        self.assertEqual(cached.kind, legacy.kind)
        self.assertEqual(cached.extra, legacy.extra)

    def test_training_forces_positive_routes_and_only_supervises_known_router_labels(self):
        model = RoutedFixture()
        data = [dict(image=torch.full((3, 2, 2), float(i)),
                     mask=torch.full((1, 2, 2), float(i < 2)),
                     label=torch.tensor(float(i < 2)), expert=torch.tensor(i if i < 2 else -1))
                for i in range(4)]
        loader = DataLoader(data, batch_size=4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        original_weight = model.router.weight.detach().clone()
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        with mock.patch("aic.engine.F.cross_entropy", wraps=torch.nn.functional.cross_entropy) as ce:
            parts = train_one_epoch(model, loader, SegmentationLoss(), optimizer, None,
                                    "cpu", scaler, router_weight=0.2)
        self.assertEqual(model.routes[:2].tolist(), [0, 1])
        self.assertTrue(((model.routes >= 0) & (model.routes < 2)).all())
        self.assertEqual(ce.call_args.args[0].shape, (2, 2))
        self.assertEqual(ce.call_args.args[1].tolist(), [0, 1])
        self.assertIn("router_loss", parts)
        self.assertFalse(torch.equal(original_weight, model.router.weight))


if __name__ == "__main__":
    unittest.main()
