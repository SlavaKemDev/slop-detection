from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import torch


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.stem = torch.nn.Module()
        self.model.stem.conv1 = torch.nn.Conv2d(3, 4, 1)

    def forward(self, value):
        batch = value.shape[0]
        return [value[:, :1], torch.zeros(batch, 1, 1, 1)]


class _FakeUnet(torch.nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.encoder = _Encoder()
        self.decoder = torch.nn.Module()
        self.segmentation_head = torch.nn.Conv2d(8, 4, 1, bias=False)
        self.classification_head = torch.nn.Sequential(torch.nn.Flatten(),
                                                       torch.nn.Linear(1, 1))


fake_smp = types.ModuleType("segmentation_models_pytorch")
fake_smp.Unet = _FakeUnet
fake_smp.encoders = types.SimpleNamespace(
    get_preprocessing_params=lambda *args, **kwargs: {
        "mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)
    }
)
previous_smp = sys.modules.get("segmentation_models_pytorch")
sys.modules["segmentation_models_pytorch"] = fake_smp
spec = importlib.util.spec_from_file_location(
    "wavelet_detail_skip_test_module",
    Path(__file__).parents[1] / "aic" / "wavelet.py",
)
wavelet_module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(wavelet_module)
if previous_smp is None:
    del sys.modules["segmentation_models_pytorch"]
else:
    sys.modules["segmentation_models_pytorch"] = previous_smp
WaveletMaxVitSegmenter = wavelet_module.WaveletMaxVitSegmenter


def _model(detail_skip: bool) -> WaveletMaxVitSegmenter:
    model = WaveletMaxVitSegmenter(
        encoder_weights=None, native_size=4, decoder_channels=(8,),
        detail_std=(2.0,) * 9, deep_supervision=False,
        detail_skip=detail_skip,
    )
    model._decode_unet = lambda features: (torch.zeros(1, 8, 2, 2), [])
    return model


def test_detail_skip_is_zero_initialized_without_changing_default_keys() -> None:
    plain = _model(False)
    skip = _model(True)
    assert plain.detail_skip is None
    assert not any(key.startswith("detail_skip.") for key in plain.state_dict())
    assert tuple(skip.detail_skip.weight.shape) == (8, 9, 1, 1)
    assert torch.count_nonzero(skip.detail_skip.weight) == 0
    assert any(parameter is skip.detail_skip.weight
               for parameter in skip.detail_parameters())
    assert skip.is_detail_parameter("detail_skip.weight")


def test_detail_skip_constructor_preserves_cpu_rng() -> None:
    torch.manual_seed(123)
    _model(False)
    expected = torch.rand(5)
    torch.manual_seed(123)
    _model(True)
    actual = torch.rand(5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_zero_detail_skip_has_exact_plain_forward() -> None:
    torch.manual_seed(321)
    plain = _model(False).eval()
    torch.manual_seed(321)
    skip = _model(True).eval()
    image = torch.rand(1, 3, 4, 4)
    plain_mask, plain_cls = plain(image)
    skip_mask, skip_cls = skip(image)
    torch.testing.assert_close(skip_mask, plain_mask, rtol=0, atol=0)
    torch.testing.assert_close(skip_cls, plain_cls, rtol=0, atol=0)


def test_forward_projects_normalized_detail_into_final_decoder() -> None:
    model = _model(True).eval()
    with torch.no_grad():
        model.detail_skip.weight.zero_()
        model.detail_skip.weight[0, 0] = 1.0
    seen = {}
    model.net.segmentation_head.register_forward_pre_hook(
        lambda module, args: seen.setdefault("decoded", args[0].detach().clone())
    )
    image = torch.zeros(1, 3, 4, 4)
    image[:, 0, 0::2, :] = 1.0
    model(image)
    # LH=(a+b-c-d)/4 = 0.5, then detail_std=2 -> 0.25.
    torch.testing.assert_close(seen["decoded"][:, 0],
                               torch.full((1, 2, 2), 0.25))


def test_detail_skip_receives_gradient_and_updates() -> None:
    model = _model(True).eval()
    image = torch.zeros(1, 3, 4, 4)
    image[:, 0, 0::2, :] = 1.0
    optimizer = torch.optim.SGD(model.detail_skip.parameters(), lr=0.5)
    before = model.detail_skip.weight.detach().clone()
    loss = model(image)[0].sum()
    loss.backward()
    assert torch.count_nonzero(model.detail_skip.weight.grad) > 0
    optimizer.step()
    assert not torch.equal(model.detail_skip.weight, before)


def test_detail_skip_rejects_frozen_detail_variant() -> None:
    try:
        WaveletMaxVitSegmenter(encoder_weights=None, native_size=4,
                               decoder_channels=(8,), detail_std=(2.0,) * 9,
                               detail_trainable=False, detail_skip=True)
    except ValueError as exc:
        assert "detail skip" in str(exc).lower()
    else:
        raise AssertionError("frozen detail variant accepted detail skip")
