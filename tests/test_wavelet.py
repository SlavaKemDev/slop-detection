from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("segmentation_models_pytorch")

from aic.wavelet import (
    NATIVE_DETAIL_STD,
    SplitWaveletInputConv,
    WaveletMaxVitSegmenter,
    adapt_combined_state,
    assert_complete_adaptation,
    expand_subpixel_output,
    haar_pack,
    haar_unpack,
)


def test_haar_round_trip_and_constant_detail_contract() -> None:
    torch.manual_seed(7)
    image = torch.rand(2, 3, 10, 14, dtype=torch.float64)
    torch.testing.assert_close(haar_unpack(haar_pack(image)), image, rtol=0, atol=1e-12)

    constant = torch.tensor([0.2, 0.5, 0.8]).view(1, 3, 1, 1).expand(1, 3, 8, 8)
    packed = haar_pack(constant)
    torch.testing.assert_close(packed[:, :3], constant[:, :, ::2, ::2])
    torch.testing.assert_close(packed[:, 3:], torch.zeros_like(packed[:, 3:]))


def test_subpixel_adaptation_preserves_nearest_logits() -> None:
    torch.manual_seed(13)
    feature = torch.randn(2, 8, 7, 9)
    weight = torch.randn(1, 8, 3, 3)
    bias = torch.randn(1)
    expected = F.interpolate(F.conv2d(feature, weight, bias, padding=1),
                             scale_factor=2, mode="nearest")
    expanded_weight, expanded_bias = expand_subpixel_output(weight, bias)
    actual = F.pixel_shuffle(
        F.conv2d(feature, expanded_weight, expanded_bias, padding=1), 2
    )
    torch.testing.assert_close(actual, expected)


class _DynamicSameConv(torch.nn.Conv2d):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        out_h = math.ceil(value.shape[-2] / self.stride[0])
        out_w = math.ceil(value.shape[-1] / self.stride[1])
        pad_h = max((out_h - 1) * self.stride[0]
                    + (self.kernel_size[0] - 1) * self.dilation[0] + 1
                    - value.shape[-2], 0)
        pad_w = max((out_w - 1) * self.stride[1]
                    + (self.kernel_size[1] - 1) * self.dilation[1] + 1
                    - value.shape[-1], 0)
        value = F.pad(value, (pad_w // 2, pad_w - pad_w // 2,
                              pad_h // 2, pad_h - pad_h // 2))
        return F.conv2d(value, self.weight, self.bias, self.stride, 0,
                        self.dilation, self.groups)


def test_split_stem_preserves_dynamic_same_subclass() -> None:
    original = _DynamicSameConv(3, 8, kernel_size=3, stride=2, padding=0)
    split = SplitWaveletInputConv.from_rgb_conv(original)
    assert type(split.ll) is _DynamicSameConv
    assert type(split.detail) is _DynamicSameConv
    assert split(torch.zeros(1, 12, 512, 512)).shape[-2:] == (256, 256)


def test_model_shapes_and_detail_freeze() -> None:
    model = WaveletMaxVitSegmenter(encoder_weights=None, native_size=1024,
                                   detail_trainable=False)
    assert tuple(model.input_std.flatten()[3:]) == pytest.approx(NATIVE_DETAIL_STD)
    assert not model.detail_parameters()[0].requires_grad
    model.train()
    with torch.no_grad():
        mask, cls, aux, edge = model(torch.rand(1, 3, 1024, 1024))
    assert mask.shape == edge.shape == (1, 1, 1024, 1024)
    assert cls.shape == (1, 1)
    assert [item.shape[-2:] for item in aux] == [(32, 32), (64, 64),
                                                 (128, 128), (256, 256)]


def test_adaptation_fails_if_a_trainable_parameter_is_missing() -> None:
    model = WaveletMaxVitSegmenter(encoder_weights=None)
    donor = {key: value for key, value in model.state_dict().items()
             if not key.endswith("aux_heads.0.weight")}
    report = adapt_combined_state(model, donor)
    with pytest.raises(RuntimeError, match="trainable target parameters"):
        assert_complete_adaptation(model, report)

