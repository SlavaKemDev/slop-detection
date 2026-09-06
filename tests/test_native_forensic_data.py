from __future__ import annotations

import io

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from aic.data import DatasetConfig, ManipulationDataset, TestDataset as InferenceDataset


class MemorySource:
    def __init__(self, images):
        self.payloads = {}
        for name, array in images.items():
            buf = io.BytesIO()
            Image.fromarray(array).save(buf, format="PNG")
            self.payloads[name] = buf.getvalue()

    def read(self, path):
        return self.payloads[path]


def fixture_data(label=1):
    yy, xx = np.indices((24, 40))
    image = np.stack([(xx % 2) * 255, (yy % 2) * 255,
                      (xx * 7 + yy * 3) % 256], axis=-1).astype(np.uint8)
    mask = np.zeros((24, 40), dtype=np.uint8)
    mask[4:16, 5:21] = 255
    index = pd.DataFrame([dict(img_path="img.png", mask_path="mask.png" if label else None,
                               label=label, recompress=0)])
    return image, mask, index, MemorySource({"img.png": image, "mask.png": mask})


def as_tensor(image):
    return torch.from_numpy((image.astype(np.float32) / 255).transpose(2, 0, 1).copy())


def test_val_views_resize_directly_from_original_and_preserve_native_gt():
    image, mask, index, source = fixture_data()
    ds = ManipulationDataset(index, source, config=DatasetConfig(
        size=8, forensic_size=16, augmentation_size=16, train=False,
        interpolation=cv2.INTER_CUBIC))
    item = ds[0]
    torch.testing.assert_close(item["image"], as_tensor(cv2.resize(image, (8, 8), interpolation=cv2.INTER_CUBIC)))
    torch.testing.assert_close(item["forensic_image"], as_tensor(cv2.resize(image, (16, 16), interpolation=cv2.INTER_CUBIC)))
    expected_mask = cv2.resize((mask > 128).astype(np.uint8), (8, 8), interpolation=cv2.INTER_NEAREST)
    np.testing.assert_array_equal(item["mask"][0].numpy(), expected_mask)
    np.testing.assert_array_equal(ds.load_native_mask(0, (24, 40)), mask > 128)
    assert (item["orig_h"], item["orig_w"]) == (24, 40)


def test_paired_augmentation_keeps_rgb_and_targets_identical():
    _, _, index, source = fixture_data()
    common = dict(size=16, augmentation_size=32, train=True, soft_mask=True,
                  aug_preset="mild_freq", seed=31, interpolation=cv2.INTER_CUBIC)
    control = ManipulationDataset(index, source, config=DatasetConfig(**common, forensic_size=16))
    treatment = ManipulationDataset(index, source, config=DatasetConfig(**common, forensic_size=32))
    for _ in range(5):
        low, high = control[0], treatment[0]
        assert torch.equal(low["image"], high["image"])
        assert torch.equal(low["mask"], high["mask"])
        assert torch.equal(low["image"], low["forensic_image"])
        assert high["forensic_image"].shape == (3, 32, 32)
        assert high["mask"].shape == (1, 16, 16)
        assert high["mask"].min() >= 0 and high["mask"].max() <= 1


def test_high_resolution_pixels_are_not_reconstructed_from_low_resolution():
    _, mask, index, _ = fixture_data()
    yy, xx = np.indices((32, 32))
    image = np.repeat((((xx + yy) % 2) * 255)[..., None], 3, axis=2).astype(np.uint8)
    source = MemorySource({"img.png": image, "mask.png": mask})
    ds = ManipulationDataset(index, source, config=DatasetConfig(
        size=16, forensic_size=32, augmentation_size=32, train=True,
        interpolation=cv2.INTER_CUBIC))
    ds.augs = A.Compose([A.HorizontalFlip(p=1)])
    item = ds[0]
    assert torch.equal(item["forensic_image"], as_tensor(image[:, ::-1]))
    assert item["forensic_image"].std() > item["image"].std() + 0.2


def test_negative_masks_and_legacy_output_contract():
    _, _, index, source = fixture_data(label=0)
    legacy = ManipulationDataset(index, source, config=DatasetConfig(size=16, train=False))[0]
    dual = ManipulationDataset(index, source, config=DatasetConfig(size=16, forensic_size=32, train=False))[0]
    assert "forensic_image" not in legacy
    assert torch.count_nonzero(dual["mask"]) == 0
    assert dual["label"].item() == 0
    assert torch.equal(legacy["image"], dual["image"])


@pytest.mark.parametrize("kwargs", [dict(forensic_size=0), dict(augmentation_size=0),
                                    dict(forensic_size=32, augmentation_size=16)])
def test_invalid_view_contract_fails_early(kwargs):
    with pytest.raises(ValueError):
        DatasetConfig(size=16, **kwargs)


def test_submission_views_match_validation_views():
    _, _, index, source = fixture_data()
    val = ManipulationDataset(index, source, config=DatasetConfig(
        size=16, forensic_size=32, train=False, interpolation=cv2.INTER_CUBIC))[0]
    test = InferenceDataset(["img.png"], source, size=16, forensic_size=32,
                       interpolation=cv2.INTER_CUBIC)[0]
    assert torch.equal(val["image"], test["image"])
    assert torch.equal(val["forensic_image"], test["forensic_image"])
