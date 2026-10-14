import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch

from aic.data import DatasetConfig, ManipulationDataset, build_train_augs
from aic.engine import seed_worker
import albumentations as A


class LightFrequencyTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.DataFrame({"img_path": ["s1.png", "s2.png"], "mask_path": ["m1.png", "m2.png"],
                                   "stage": ["stage1", "stage2"], "label": [1, 1], "expert": [0, 1],
                                   "recompress": [0, 0]})
        self.image = np.random.default_rng(8).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        self.mask = np.zeros((64, 64), dtype=np.uint8)
        self.mask[20:36, 20:36] = 1

    def dataset(self, light=False, train=True):
        dataset = ManipulationDataset(self.index, object(), config=DatasetConfig(
            size=64, train=train, seed=42, stage2_aug_preset="lightfreq" if light else None))
        dataset._load_image = lambda idx: self.image.copy()
        dataset._load_mask = lambda idx, shape: self.mask.copy()
        return dataset

    def test_lightfreq_keeps_geometry_color_and_only_high_quality_jpeg(self):
        base = build_train_augs(64, "base", seed=42)
        light = build_train_augs(64, "lightfreq", seed=42)
        self.assertEqual(base.to_dict()["transform"]["transforms"][:-2],
                         light.to_dict()["transform"]["transforms"][:-1])
        compression = light.transforms[-1]
        self.assertIsInstance(compression, A.ImageCompression)
        self.assertEqual(compression.quality_range, (85, 100))
        self.assertEqual(compression.p, 0.2)
        self.assertEqual(compression.compression_type, "jpeg")
        forbidden = (A.GaussianBlur, A.Downscale, A.GaussNoise, A.OneOf)
        self.assertFalse(any(isinstance(t, forbidden) for t in light.transforms))

    def test_stage1_seeded_outputs_and_validation_remain_unchanged(self):
        base, light = self.dataset(), self.dataset(light=True)
        for _ in range(12):
            expected, actual = base[0], light[0]
            for key in ("image", "mask", "label", "expert"):
                self.assertTrue(torch.equal(expected[key], actual[key]), key)
            light[1]  # Stage2 uses its own preset, never the stage1 Compose.
        base_val, light_val = self.dataset(train=False), self.dataset(light=True, train=False)
        self.assertIsNone(light_val.stage2_augs)
        for index in (0, 1):
            for key in ("image", "mask", "label", "expert"):
                self.assertTrue(torch.equal(base_val[index][key], light_val[index][key]), key)

    def test_stage2_dispatch_keeps_post_augmentation_label_policy(self):
        dataset = self.dataset(light=True)
        dataset.augs = mock.Mock(side_effect=lambda **kw: kw)
        dataset.stage2_augs = mock.Mock(side_effect=lambda image, mask: {"image": image, "mask": np.zeros_like(mask)})
        stage1, stage2 = dataset[0], dataset[1]
        self.assertEqual(dataset.augs.call_count, 1)
        self.assertEqual(dataset.stage2_augs.call_count, 1)
        self.assertEqual(stage1["label"].item(), 1)
        self.assertEqual(stage1["expert"].item(), 0)
        self.assertEqual(stage2["label"].item(), 0)
        self.assertEqual(stage2["expert"].item(), -1)

    def test_stage_specific_preset_requires_stage_metadata(self):
        with self.assertRaisesRegex(ValueError, "manifest stage"):
            ManipulationDataset(self.index.drop(columns="stage"), object(),
                                config=DatasetConfig(stage2_aug_preset="lightfreq"))

    def test_worker_specific_seed_reaches_both_presets_and_preserves_base_default(self):
        for with_stage2 in (False, True):
            for seed in (2**32 + 123, 2**32 + 987):
                with self.subTest(stage2=with_stage2, seed=seed):
                    dataset = SimpleNamespace(augs=mock.Mock(), stage2_augs=mock.Mock() if with_stage2 else None)
                    worker = SimpleNamespace(dataset=dataset)
                    with mock.patch("aic.engine.torch.initial_seed", return_value=seed), mock.patch(
                        "aic.engine.torch.utils.data.get_worker_info", return_value=worker
                    ), mock.patch("aic.engine.random.seed") as python_seed, mock.patch("aic.engine.np.random.seed") as numpy_seed:
                        seed_worker(0)
                    expected = seed % 2**32
                    python_seed.assert_called_once_with(expected)
                    numpy_seed.assert_called_once_with(expected)
                    dataset.augs.set_random_seed.assert_called_once_with(expected)
                    if with_stage2:
                        dataset.stage2_augs.set_random_seed.assert_called_once_with(expected)


if __name__ == "__main__":
    unittest.main()
