from __future__ import annotations

import numpy as np
import pytest
import torch

from aic.model import build_model
from aic.engine import collect_val_stats, train_one_epoch
from aic.losses import SegmentationLoss


def small_model(**kwargs):
    return build_model(encoder="resnet18", encoder_weights=None,
                       decoder_channels=(32, 16, 8, 4, 2),
                       decoder_attention=None, deep_supervision=False, **kwargs)


def test_explicit_same_input_preserves_existing_forward_and_checkpoint():
    torch.manual_seed(3)
    model = small_model().eval()
    configured = small_model(forensic_input_size=32).eval()
    configured.load_state_dict(model.state_dict(), strict=True)
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        expected = model(x)
        actual = configured(x, forensic_image=x)
    assert model.state_dict().keys() == configured.state_dict().keys()
    for want, got in zip(expected, actual):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_native_input_changes_mask_not_encoder_classifier_and_has_gradient():
    model = small_model(forensic_input_size=64).eval()
    with torch.no_grad():
        model.forensic_fusion.weight.fill_(0.1)
    x = torch.rand(2, 3, 32, 32)
    native = torch.rand(2, 3, 64, 64, requires_grad=True)
    mask, cls = model(x, forensic_image=native)
    mask_zero, cls_zero = model(x, forensic_image=torch.zeros_like(native))
    assert mask.shape == (2, 1, 32, 32)
    torch.testing.assert_close(cls, cls_zero, rtol=0, atol=0)
    assert not torch.allclose(mask, mask_zero)
    mask.square().mean().backward()
    assert native.grad is not None and native.grad.abs().sum() > 0
    assert model.forensic.bayar.weight.grad.abs().sum() > 0


def test_configured_native_input_cannot_silently_fall_back_to_rgb():
    model = small_model(forensic_input_size=64).eval()
    image = torch.rand(2, 3, 32, 32)
    with pytest.raises(ValueError, match="forensic"):
        model(image)
    for wrong in (image, torch.rand(1, 3, 64, 64), torch.rand(2, 1, 64, 64)):
        with pytest.raises(ValueError, match="forensic"):
            model(image, forensic_image=wrong)


class TwoViewSegmenter(torch.nn.Module):
    """Tiny real trainable boundary model; missing forwarding changes outputs."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, image, forensic_image=None):
        if forensic_image is None:
            raise ValueError("forensic image was not forwarded")
        score = forensic_image.mean(dim=(1, 2, 3)) * self.weight
        mask = score[:, None, None, None].expand(-1, 1, *image.shape[-2:])
        return mask, score[:, None]


class TinyLoader:
    dataset = None

    def __init__(self):
        self.dataset = self

    def __len__(self):
        return 1

    def __iter__(self):
        yield {"image": torch.zeros(2, 3, 4, 4),
               "forensic_image": torch.ones(2, 3, 8, 8),
               "mask": torch.ones(2, 1, 4, 4), "label": torch.ones(2),
               "orig_h": torch.tensor([4, 4]), "orig_w": torch.tensor([4, 4]),
               "index": torch.tensor([0, 1])}

    def load_native_mask(self, idx, shape):
        return np.ones(shape, dtype=bool)


def test_validation_forwards_native_tensor_to_real_model():
    stats = collect_val_stats(TwoViewSegmenter(), TinyLoader(), "cpu", np.array([0.5]))
    np.testing.assert_allclose(stats.dice, 1, atol=1e-6)
    np.testing.assert_allclose(stats.cls_prob, 0.7310586, atol=1e-6)


def test_training_forwards_native_tensor_and_updates_parameter():
    model = TwoViewSegmenter()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    losses = train_one_epoch(model, TinyLoader(), SegmentationLoss(), optimizer,
                             scheduler, "cpu", scaler)
    assert np.isfinite(losses["total"])
    assert model.weight.item() != 1.0
