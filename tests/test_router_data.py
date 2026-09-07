from __future__ import annotations

import pandas as pd
from PIL import Image

from aic.data import RouterDataset
from aic.sources import LocalSource


def test_router_dataset_marks_truncated_images_invalid(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(image_dir / "valid.jpg")
    (image_dir / "broken.jpg").write_bytes((image_dir / "valid.jpg").read_bytes()[:-20])

    index = pd.DataFrame({
        "img_path": ["broken.jpg", "valid.jpg"],
        "mask_path": [None, None],
        "label": [0, 0],
        "area_frac": [0.0, 0.0],
        "recompress": [0, 0],
        "kind": ["stage1_neg", "src_neg"],
    })
    dataset = RouterDataset(
        index, LocalSource(image_dir), size=16, train=False,
        augmentation_size=None,
    )

    broken = dataset[0]
    valid = dataset[1]

    assert not broken["valid"]
    assert broken["official_negative"]
    assert broken["image"].shape == (3, 16, 16)
    assert valid["valid"]
    assert not valid["official_negative"]
