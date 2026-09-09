from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch.utils.data import DataLoader

from aic.losses import SegmentationLoss
from aic.scout_moe.checkpoint import extract_expert_state
from aic.scout_moe.losses import area_classes
from aic.scout_moe.model import build_scout
from aic.scout_moe.routes import _predict, choose_route_threshold
from aic.scout_moe.common import aligned_index_and_manifest
from aic.scout_moe.train_expert import route_sampling_weights
from aic.scout_moe.training import train_expert_epoch


def test_scout_exposes_segmentation_and_selector_heads():
    model = build_scout(encoder_weights=None, deep_supervision=True)
    model.train()
    output = model.forward_all(torch.rand(2, 3, 320, 320))
    assert output.mask_logits.shape == (2, 1, 320, 320)
    assert output.confidence_logits.shape == output.mask_logits.shape
    assert output.fake_logits.shape == (2, 1)
    assert output.area_logits.shape == (2, 4)
    assert output.route_logits.shape == (2, 2)
    assert [tuple(item.shape[-2:]) for item in output.aux_logits] == [
        (20, 20), (40, 40), (80, 80), (160, 160)
    ]


def test_area_classes_follow_metric_buckets():
    mask = torch.zeros(4, 1, 100, 100)
    mask[1, :, :5, :10] = 1       # 0.5%
    mask[2, :, :10, :20] = 1      # 2%
    mask[3, :, :20, :20] = 1      # 4%
    label = torch.tensor([0.0, 1.0, 1.0, 1.0])
    assert area_classes(mask, label).tolist() == [0, 1, 2, 3]


def test_route_sampling_keeps_negatives_and_overlap():
    index = pd.DataFrame({
        "label": [1, 1, 0, 0],
        "area_frac": [0.005, 0.3, 0.0, 0.0],
    })
    manifest = pd.DataFrame({"p_small": [0.9, 0.1, 0.8, 0.2]})
    small = route_sampling_weights(index, manifest, "small", 0.25, 0.10, 0.0)
    general = route_sampling_weights(index, manifest, "generalist", 0.25, 0.10, 0.0)
    assert small[0] > small[1]
    assert general[1] > general[0]
    assert abs(small[2:].sum() - 0.10) < 1e-9
    assert abs(general[2:].sum() - 0.10) < 1e-9
    assert min(small[:2]) > 0 and min(general[:2]) > 0


def test_extract_expert_strips_only_selected_prefix():
    checkpoint = {"model": {
        "router.weight": torch.tensor([0.0]),
        "experts.0.weight": torch.tensor([1.0]),
        "experts.1.weight": torch.tensor([2.0]),
    }}
    state = extract_expert_state(checkpoint, 1, use_ema=False)
    assert list(state) == ["weight"]
    assert state["weight"].item() == 2.0


def test_route_threshold_keeps_both_train_routes_alive():
    probabilities = torch.linspace(0.55, 0.95, 100).numpy()
    threshold = choose_route_threshold(probabilities, requested=0.5, min_fraction=0.10)
    assert int((probabilities <= threshold).sum()) == 10
    assert int((probabilities > threshold).sum()) == 90


def test_expert_epoch_steps_for_final_partial_accumulation_window():
    class TinyExpert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mask = torch.nn.Conv2d(3, 1, 1)
            self.cls = torch.nn.Linear(3, 1)

        def forward(self, image, forensic_image=None):
            return self.mask(image), self.cls(image.mean(dim=(-2, -1)))

    class StepCounter:
        def __init__(self):
            self.steps = 0

        def step(self):
            self.steps += 1

    items = []
    for _ in range(3):
        items.append({
            "image": torch.rand(3, 8, 8),
            "forensic_image": torch.rand(3, 8, 8),
            "mask": torch.ones(1, 8, 8),
            "label": torch.tensor(1.0),
        })
    model = TinyExpert()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scheduler = StepCounter()
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    result = train_expert_epoch(
        model, DataLoader(items, batch_size=1), SegmentationLoss(),
        optimizer, scheduler, scaler, device="cpu", amp_dtype=torch.float16,
        accumulation=2, channels_last=False, grad_clip=1.0, log_every=10,
    )
    assert scheduler.steps == 2
    assert result["total"] > 0


def test_route_export_skips_invalid_rows():
    class Router(torch.nn.Module):
        def forward_all(self, image, forensic_image=None):
            batch = len(image)
            return SimpleNamespace(
                route_logits=torch.zeros(batch, 2),
                fake_logits=torch.zeros(batch, 1),
                area_logits=torch.zeros(batch, 4),
            )

    batch = {
        "image": torch.rand(2, 3, 8, 8),
        "index": torch.tensor([0, 1]),
        "valid": torch.tensor([True, False]),
    }
    predictions, skipped = _predict(
        Router(), [batch], "cpu", torch.float16, channels_last=False
    )
    assert predictions["dataset_index"].tolist() == [0]
    assert skipped == [1]


def test_expert_index_aligns_to_valid_route_manifest():
    index = pd.DataFrame({
        "img_path": ["a.jpg", "broken.jpg", "c.jpg"],
        "group": ["a", "broken", "c"],
        "label": [1, 1, 0],
    })
    manifest = index.iloc[[0, 2]][["img_path", "group"]].copy()
    manifest["p_small"] = [0.8, 0.1]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "routes.csv"
        manifest.to_csv(path, index=False)
        aligned, loaded = aligned_index_and_manifest(index, path)
    assert aligned["img_path"].tolist() == ["a.jpg", "c.jpg"]
    assert loaded["p_small"].tolist() == [0.8, 0.1]
