from __future__ import annotations

from argparse import Namespace
import importlib.util
import sys
import types

import pandas as pd
import pytest
import torch

if importlib.util.find_spec("albumentations") is None:
    sys.modules.setdefault("albumentations", types.ModuleType("albumentations"))
if importlib.util.find_spec("segmentation_models_pytorch") is None:
    smp = types.ModuleType("segmentation_models_pytorch")
    smp.encoders = types.SimpleNamespace()
    sys.modules.setdefault("segmentation_models_pytorch", smp)

from aic.index import filter_train_groups
from aic.sources import MultiRootSource
from aic.data import make_balanced_sampler
from aic.train import (_architecture_version, _make_optimizer, _resolved_sampler_seed, parse_args,
                       _validate_wavelet_resume_checkpoint)
from aic.wavelet import WaveletMaxVitSegmenter


class _ToyWavelet(torch.nn.Module):
    def __init__(self, detail_trainable: bool) -> None:
        super().__init__()
        self.net = torch.nn.Module()
        self.net.encoder = torch.nn.Module()
        self.net.encoder.model = torch.nn.Module()
        self.net.encoder.model.stem = torch.nn.Module()
        self.net.encoder.model.stem.conv1 = torch.nn.Module()
        self.net.encoder.model.stem.conv1.detail = torch.nn.Linear(2, 2, bias=False)
        self.net.encoder.body = torch.nn.Linear(2, 2)
        self.detail_skip = torch.nn.Conv2d(9, 8, 1, bias=False)
        self.head = torch.nn.Linear(2, 1)
        self.net.encoder.model.stem.conv1.detail.weight.requires_grad_(detail_trainable)
        self.detail_skip.weight.requires_grad_(detail_trainable)

    is_detail_parameter = staticmethod(WaveletMaxVitSegmenter.is_detail_parameter)


def _args() -> Namespace:
    return Namespace(lr=1.5e-5, encoder_lr_scale=1.0,
                     detail_lr_scale=10.0, weight_decay=1e-2)


def test_optimizer_has_disjoint_named_detail_group() -> None:
    model = _ToyWavelet(detail_trainable=True)
    optimizer = _make_optimizer(model, _args(), "cpu")
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert groups["encoder"]["lr"] == 1.5e-5
    assert groups["rest"]["lr"] == 1.5e-5
    assert groups["detail"]["lr"] == pytest.approx(1.5e-4, rel=1e-12, abs=0)
    assert any(parameter is model.detail_skip.weight
               for parameter in groups["detail"]["params"])
    ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    assert len(ids) == len(set(ids))


def test_optimizer_omits_frozen_detail() -> None:
    model = _ToyWavelet(detail_trainable=False)
    optimizer = _make_optimizer(model, _args(), "cpu")
    assert "detail" not in {group["name"] for group in optimizer.param_groups}
    included = {id(parameter) for group in optimizer.param_groups
                for parameter in group["params"]}
    assert id(model.net.encoder.model.stem.conv1.detail.weight) not in included
    assert id(model.detail_skip.weight) not in included


def test_wavelet_detail_skip_cli_and_checkpoint_version(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train", "--architecture", "wavelet",
                                      "--wavelet-detail-skip"])
    args = parse_args()
    assert args.wavelet_detail_skip is True
    assert _architecture_version(args) == 6

    monkeypatch.setattr(sys, "argv", ["train", "--architecture", "wavelet"])
    assert _architecture_version(parse_args()) == 4


@pytest.mark.parametrize("argv", [
    ["train", "--architecture", "combined", "--wavelet-detail-skip"],
    ["train", "--architecture", "wavelet", "--wavelet-variant", "ll_only",
     "--wavelet-detail-skip"],
])
def test_wavelet_detail_skip_cli_rejects_non_detail_modes(monkeypatch, argv) -> None:
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        parse_args()


def _resume_args(**overrides) -> Namespace:
    values = dict(
        architecture="wavelet", wavelet_variant="detail",
        wavelet_detail_skip=True, size=1024,
        encoder="tu-maxvit_tiny_tf_512.in1k",
        decoder_channels=[128, 64, 32, 16, 8],
        no_deep_supervision=False,
    )
    values.update(overrides)
    return Namespace(**values)


def _resume_checkpoint(**saved_overrides) -> dict:
    saved = vars(_resume_args()).copy()
    saved.update(saved_overrides)
    return {"architecture_version": 6, "args": saved,
            "model": {"weight": torch.tensor([1.0])},
            "ema": {"weight": torch.tensor([2.0])}}


def test_wavelet_resume_rejects_missing_ema_before_state_load() -> None:
    checkpoint = _resume_checkpoint()
    checkpoint["ema"] = None
    with pytest.raises(ValueError, match="EMA"):
        _validate_wavelet_resume_checkpoint(
            _resume_args(), checkpoint, ema_enabled=True
        )


@pytest.mark.parametrize("field,value", [
    ("size", 512),
    ("encoder", "other"),
    ("decoder_channels", [64, 32, 16, 8]),
    ("no_deep_supervision", True),
    ("wavelet_variant", "ll_only"),
    ("wavelet_detail_skip", False),
])
def test_wavelet_resume_rejects_architecture_changes(field, value) -> None:
    with pytest.raises(ValueError, match=field):
        _validate_wavelet_resume_checkpoint(
            _resume_args(), _resume_checkpoint(**{field: value}), ema_enabled=True
        )


def test_wavelet_resume_accepts_tuple_or_list_decoder_channels() -> None:
    checkpoint = _resume_checkpoint(decoder_channels=(128, 64, 32, 16, 8))
    _validate_wavelet_resume_checkpoint(
        _resume_args(), checkpoint, ema_enabled=True
    )


def test_multi_root_source_and_group_manifest_fail_closed(tmp_path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (second / "sample.bin").write_bytes(b"native")
    source = MultiRootSource([first, second])
    assert source.read("sample.bin") == b"native"
    assert source.exists("sample.bin")

    frame = pd.DataFrame({"group": ["a", "b"], "value": [1, 2]})
    assert filter_train_groups(frame, ["b"])["value"].tolist() == [2]
    with pytest.raises(ValueError, match="unknown train groups"):
        filter_train_groups(frame, ["missing"])
    with pytest.raises(ValueError, match="empty"):
        filter_train_groups(frame, [])


def test_sampler_seed_defaults_to_global_seed_without_changing_validation_seed(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train", "--seed", "7"])
    default = parse_args()
    assert default.seed == 7
    assert default.sampler_seed is None
    assert _resolved_sampler_seed(default) == 7

    monkeypatch.setattr(sys, "argv", ["train", "--seed", "7", "--sampler-seed", "43"])
    overridden = parse_args()
    assert overridden.seed == 7
    assert overridden.sampler_seed == 43
    assert _resolved_sampler_seed(overridden) == 43


def test_sampler_seed_override_is_deterministic_and_changes_sampled_indices() -> None:
    frame = pd.DataFrame({"label": [1, 1, 1, 1, 0, 0]})

    def sequence(seed: int) -> list[int]:
        sampler = make_balanced_sampler(
            frame, neg_fraction=.25, seed=seed, num_samples=24, small_boost=0,
        )
        assert sampler is not None
        return list(sampler)

    seed_42_first = sequence(42)
    seed_42_second = sequence(42)
    seed_43_first = sequence(43)
    seed_43_second = sequence(43)
    assert seed_42_first == seed_42_second
    assert seed_43_first == seed_43_second
    assert seed_42_first != seed_43_first
