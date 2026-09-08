"""Dependency-light end-to-end smoke suite for MoE v6."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml
from requests.exceptions import ChunkedEncodingError

from aic import bootstrap
from aic.launch import commands
from aic.calibrate_moe import parse_args as parse_calibration_args
from aic.eval_moe import parse_args as parse_holdout_args
from aic.finetune_moe import parse_args as parse_finetune_args
from aic.losses import SegmentationLoss
from aic.moe import SoftToHardMoE
from aic.moe_flops import measure
from aic.moe_policy import DeploymentPolicy, postprocess_probability
from aic.moe_training import (RoutingScheduleConfig, moe_loss,
                              routing_regularizers, schedule_at)
from aic.run_data import resolve_train_data
from aic.tracking import CometTracker
from aic.train_moe import parse_args as parse_training_args


class FixedRouter(torch.nn.Module):
    num_experts = 3

    def forward(self, image):
        return image.new_tensor([[0.0, 3.0, 1.0]]).expand(image.shape[0], -1)


class CountingExpert(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value
        self.calls = 0

    def forward(self, image, forensic_image=None):
        assert forensic_image is not None
        self.calls += 1
        mask = image.new_full((image.shape[0], 1, *image.shape[-2:]), self.value)
        cls = image.new_full((image.shape[0], 1), self.value)
        if self.training:
            return mask, cls, [mask * 0.5], mask * 0.25
        return mask, cls


class FakeProgress:
    def __init__(self):
        self.total = 0

    def update(self, value):
        self.total += value


class FakeResponse:
    status_code = 206

    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_content(self, chunk_size):
        del chunk_size
        yield from self.chunks
        if self.error is not None:
            raise self.error


class FakeSession:
    def __init__(self, responses, requested_ranges):
        self.responses = responses
        self.requested_ranges = requested_ranges

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def get(self, _, *, headers, **__):
        self.requested_ranges.append(headers["Range"])
        return self.responses.pop(0)


def main() -> None:
    json.loads((ROOT / "solution.ipynb").read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / "configs/moe_v6.yaml").read_text(encoding="utf-8"))
    generated = commands(config)
    assert set(generated) == {"budget", "train", "calibrate", "holdout"}
    assert generated["train"][2] == "aic.train_moe"
    assert "--data" not in generated["train"]
    assert "--index" not in generated["train"]
    assert generated["train"][generated["train"].index("--data-root") + 1] == "data"
    assert "--comet-project" in generated["train"]
    assert "--comet-tags" in generated["train"]
    finetune_config = yaml.safe_load(
        (ROOT / "configs/moe_v6_finetune.yaml").read_text(encoding="utf-8")
    )
    finetune_generated = commands(finetune_config)
    assert finetune_generated["finetune"][2] == "aic.finetune_moe"
    assert finetune_generated["train"] == finetune_generated["finetune"]
    assert "--init-checkpoint" in finetune_generated["finetune"]
    assert "--active-experts" in finetune_generated["finetune"]
    with patch.object(
        sys, "argv", [finetune_generated["finetune"][2],
                      *finetune_generated["finetune"][3:]],
    ):
        finetune_args = parse_finetune_args()
    assert finetune_args.active_experts == [0, 2]
    assert finetune_args.route_loss_reduction == "balanced"
    hse_config = yaml.safe_load(
        (ROOT / "configs/moe_v6_hse.yaml").read_text(encoding="utf-8")
    )
    hse_generated = commands(hse_config)
    assert "--no-auto-data" in hse_generated["train"]
    assert "--no-comet" in hse_generated["train"]
    assert "/scratch/ws/aaturevich-aic/data_native" in hse_generated["train"]
    for stage, parser in (
        ("train", parse_training_args),
        ("calibrate", parse_calibration_args),
        ("holdout", parse_holdout_args),
    ):
        with patch.object(sys, "argv", [generated[stage][2], *generated[stage][3:]]):
            parser()

    # Explicit data resolution is tested without touching the network. Auto
    # mode itself is deliberately not invoked by smoke tests.
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        images, masks = root / "images", root / "masks"
        images.mkdir()
        masks.mkdir()
        index = root / "train.csv"
        index.write_text("img_path,gt_path\n", encoding="utf-8")
        resolved = resolve_train_data(
            project_root=root, data_root="managed-data",
            image_root=images, mask_root=masks, index_path=index,
            no_auto_data=True,
        )
        assert resolved.image_root == images.resolve()
        assert resolved.mask_root == masks.resolve()
        assert resolved.index_path == index.resolve()
        try:
            resolve_train_data(
                project_root=root, data_root="managed-data", no_auto_data=True
            )
        except ValueError:
            pass
        else:
            raise AssertionError("no-auto-data accepted absent explicit paths")

        part = root / "part-00000"
        requested_ranges = []
        responses = [
            FakeResponse([b"abc"], ChunkedEncodingError("broken stream")),
            FakeResponse([b"defghij"]),
        ]
        progress = FakeProgress()
        with (
            patch.object(
                bootstrap, "_session",
                side_effect=lambda: FakeSession(responses, requested_ranges),
            ),
            patch.object(bootstrap.time, "sleep"),
        ):
            bootstrap._download_range(
                "https://example.invalid/data", part, 0, 9,
                progress, threading.Lock(), max_attempts=2,
            )
        assert part.read_bytes() == b"abcdefghij"
        assert requested_ranges == ["bytes=0-9", "bytes=3-9"]
        assert progress.total == 10

        class FakeExperiment:
            def set_name(self, _):
                pass

            def add_tag(self, _):
                pass

            def get_key(self):
                return "new-key"

            def end(self):
                pass

        starts = []

        def fake_start(**kwargs):
            starts.append(kwargs)
            return FakeExperiment()

        comet_dir = root / "comet-fresh"
        comet_dir.mkdir()
        (comet_dir / "comet.json").write_text(
            json.dumps({"experiment_key": "stale-key"}), encoding="utf-8"
        )
        fake_comet = types.SimpleNamespace(start=fake_start)
        with (
            patch.dict(sys.modules, {"comet_ml": fake_comet}),
            patch.dict("os.environ", {"COMET_API_KEY": "fake"}),
        ):
            tracker = CometTracker(
                enabled=True, project_name="test", workspace=None,
                experiment_name="fresh", mode="online", run_dir=comet_dir,
                resume_existing=False,
            )
            tracker.end()
        assert "experiment_key" not in starts[-1]

        resume_dir = root / "comet-resume"
        resume_dir.mkdir()
        (resume_dir / "comet.json").write_text(
            json.dumps({"experiment_key": "resume-key"}), encoding="utf-8"
        )
        with (
            patch.dict(sys.modules, {"comet_ml": fake_comet}),
            patch.dict("os.environ", {"COMET_API_KEY": "fake"}),
        ):
            tracker = CometTracker(
                enabled=True, project_name="test", workspace=None,
                experiment_name="resume", mode="online", run_dir=resume_dir,
                resume_existing=True,
            )
            tracker.end()
        assert starts[-1]["experiment_key"] == "resume-key"

    image = torch.rand(2, 3, 8, 8)
    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(3.0)]
    moe = SoftToHardMoE(FixedRouter(), experts)
    dense = moe.forward_dense(image, forensic_image=image, hard_mix=0.0)
    assert [expert.calls for expert in experts] == [1, 1, 1]
    assert dense.aux_logits is not None and dense.edge_logits is not None
    train_loss, parts = moe_loss(
        dense, SegmentationLoss(), torch.ones(2, 1, 8, 8), torch.ones(2),
        schedule_at(0.0, RoutingScheduleConfig()),
    )
    assert train_loss.isfinite() and parts["total"] > 0
    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(3.0)]
    moe = SoftToHardMoE(FixedRouter(), experts)
    masks, classes, routes = moe(image, forensic_image=image, return_route=True)
    assert routes.tolist() == [1, 1]
    assert [expert.calls for expert in experts] == [0, 1, 0]
    assert torch.all(masks == 2) and torch.all(classes == 2)

    experts = [CountingExpert(1.0), CountingExpert(2.0), CountingExpert(3.0)]
    moe = SoftToHardMoE(FixedRouter(), experts)
    moe.set_active_experts([0, 2])
    masks, _, routes = moe(image, forensic_image=image, return_route=True)
    assert routes.tolist() == [2, 2]
    assert [expert.calls for expert in experts] == [0, 0, 1]
    assert torch.all(masks == 3)

    class BFloat16Expert(CountingExpert):
        def forward(self, image, forensic_image=None):
            mask, cls = super().forward(image, forensic_image)
            return mask.to(torch.bfloat16), cls.to(torch.bfloat16)

    typed = SoftToHardMoE(
        FixedRouter(), [BFloat16Expert(1.0) for _ in range(3)]
    ).eval()
    typed_masks, typed_classes = typed(image, forensic_image=image)
    assert typed_masks.dtype == typed_classes.dtype == torch.bfloat16

    uncertainty, death = routing_regularizers(torch.eye(3))
    assert uncertainty < 1e-6 and death < 1e-6
    assert schedule_at(0.0, RoutingScheduleConfig()).hard_mix == 0.0
    assert schedule_at(1.0, RoutingScheduleConfig()).hard_mix == 1.0

    policy = DeploymentPolicy(pixel_threshold=0.5, cls_threshold=0.5)
    probability = np.ones((8, 8), dtype=np.float32)
    assert postprocess_probability(probability, 0.9, 8, 8, policy).all()
    assert not postprocess_probability(probability, 0.1, 8, 8, policy).any()

    budget = measure("cpu")
    assert budget["passed"], budget["errors"]
    assert budget["minimum_margin_gflops"] >= 2.0
    assert budget["experts_executed_per_deployed_image"] == 1
    print(json.dumps(budget, indent=2, ensure_ascii=False))
    print("MoE v6 smoke tests passed")


if __name__ == "__main__":
    main()
