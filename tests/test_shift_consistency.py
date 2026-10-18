from __future__ import annotations

import io

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from timm.layers import DropPath

from aic.data import DatasetConfig, ManipulationDataset
from aic.engine import train_one_epoch
from aic.shift import shift_consistency_loss


class MemorySource:
    def __init__(self, image, mask):
        self.payloads = {}
        for name, value in (("image.png", image), ("mask.png", mask)):
            stream = io.BytesIO()
            Image.fromarray(value).save(stream, format="PNG")
            self.payloads[name] = stream.getvalue()

    def read(self, path):
        return self.payloads[path]


def dataset(shape=(32, 40), **kwargs):
    yy, xx = np.indices(shape)
    image = np.stack((xx % 251, yy % 251, (xx * 11 + yy * 7) % 251), axis=-1).astype(np.uint8)
    mask = ((xx + yy) % 7 < 3).astype(np.uint8) * 255
    source = MemorySource(image, mask)
    index = pd.DataFrame([dict(img_path="image.png", mask_path="mask.png", label=1, recompress=0)])
    cfg = dict(size=16, native_crop=True, shift_max=4, aug_preset="shift") | kwargs
    return ManipulationDataset(index, source, config=DatasetConfig(**cfg)), image, mask


def overlap(first, second, shift):
    dy, dx = map(int, shift)
    h, w = first.shape[-2:]
    y0, y1, x0, x1 = max(0, dy), min(h, h + dy), max(0, dx), min(w, w + dx)
    return first[..., y0:y1, x0:x1], second[..., y0 - dy:y1 - dy, x0 - dx:x1 - dx]


@pytest.mark.parametrize("overrides", [
    dict(shift_max=-1), dict(shift_max=5), dict(shift_max=True), dict(shift_max=1.5),
    dict(native_crop=False), dict(input_scale=2), dict(forensic_size=16), dict(teacher_size=16),
    dict(resample_aug=0.1), dict(fit1024=0.1), dict(aug_preset="base"), dict(augmentation_size=20),
])
def test_shift_config_rejects_incompatible_inputs(overrides):
    with pytest.raises(ValueError):
        DatasetConfig(**(dict(size=16, native_crop=True, shift_max=4, aug_preset="shift") | overrides))


@pytest.mark.parametrize("augmentation_size", [None, 1024])
def test_paired_views_share_one_augmentation_and_exact_integer_pixels(monkeypatch, augmentation_size):
    ds, _, _ = dataset(augmentation_size=augmentation_size)
    seen = []

    def augment(*, image, mask):
        changed = image ^ np.uint8(17)
        seen.append((changed, mask))
        return dict(image=changed, mask=mask)

    ds.augs = augment
    monkeypatch.setattr(cv2, "resize", lambda *args, **kwargs: pytest.fail("paired views must not resample"))
    item = ds[0]
    assert len(seen) == 1
    assert seen[0][0].shape == (24, 24, 3)
    assert item["shift"].dtype == torch.int64 and item["shift"].shape == (2,)
    assert 0 < item["shift"].abs().max() <= 4
    torch.testing.assert_close(*overlap(item["image"], item["image_shift"], item["shift"]), rtol=0, atol=0)
    torch.testing.assert_close(*overlap(item["mask"], item["mask_shift"], item["shift"]), rtol=0, atol=0)
    expected = torch.from_numpy(seen[0][0][4:20, 4:20].transpose(2, 0, 1).copy()).float() / 255
    torch.testing.assert_close(item["image"], expected, rtol=0, atol=0)
    for suffix in ("", "_shift"):
        assert item[f"label{suffix}"].item() == float(item[f"mask{suffix}"].max() > 0.5)


def test_small_images_are_reflect_padded_before_native_pairing(monkeypatch):
    ds, image, _ = dataset(shape=(3, 7))
    ds.augs = lambda **views: views
    monkeypatch.setattr(cv2, "resize", lambda *args, **kwargs: pytest.fail("small shift views must not upscale"))
    item = ds[0]
    padded = np.pad(image, ((0, 21), (0, 17), (0, 0)), mode="reflect")
    expected = torch.from_numpy(padded[4:20, 4:20].transpose(2, 0, 1).copy()).float() / 255
    torch.testing.assert_close(item["image"], expected, rtol=0, atol=0)
    torch.testing.assert_close(*overlap(item["image"], item["image_shift"], item["shift"]), rtol=0, atol=0)
    assert (item["orig_h"], item["orig_w"]) == (3, 7)


def test_each_crop_gets_its_own_mask_and_label(monkeypatch):
    ds, _, _ = dataset()
    canvas = np.zeros((24, 24, 3), np.uint8)
    mask = np.zeros((24, 24), np.uint8)
    mask[4, 4] = 1
    monkeypatch.setattr(ds, "_native_crop", lambda *args: (canvas, mask))
    ds.augs = lambda **views: views
    monkeypatch.setattr(np.random, "randint", lambda *args, **kwargs: 43)  # (dy=0, dx=4), excluding zero offset.
    item = ds[0]
    assert item["shift"].tolist() == [0, 4]
    assert item["label"].item() == 1 and item["label_shift"].item() == 0
    assert item["mask"].sum().item() == 1 and item["mask_shift"].sum().item() == 0


@pytest.mark.parametrize("missing", ["image.png", "mask.png"])
def test_missing_pair_source_fails_with_path_instead_of_resampling(missing):
    ds, _, _ = dataset()
    del ds.img_source.payloads[missing]
    with pytest.raises(RuntimeError, match=missing) as error:
        ds[0]
    assert isinstance(error.value.__cause__, KeyError)


def test_disabled_pairing_and_validation_keep_legacy_contract():
    legacy, _, _ = dataset(train=False, shift_max=0, aug_preset="base", native_crop=False)
    ignored, _, _ = dataset(train=False, shift_max=4, aug_preset="base", native_crop=False)
    a, b = legacy[0], ignored[0]
    assert "image_shift" not in a and "image_shift" not in b
    for key in ("image", "mask", "label"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


@pytest.mark.parametrize("dy,dx", [(1, 0), (-1, 0), (0, 4), (0, -4), (2, -3)])
def test_aligned_overlap_loss_is_zero_for_same_global_pixels(dy, dx):
    canvas = torch.randn(1, 1, 24, 24)
    first = canvas[:, :, 4:20, 4:20]
    second = canvas[:, :, 4 + dy:20 + dy, 4 + dx:20 + dx]
    assert shift_consistency_loss(first, second, torch.tensor([[dy, dx]]), halo=2).item() == 0
    assert shift_consistency_loss(first, second, torch.zeros((1, 2), dtype=torch.int64), halo=2).item() > 0


def test_loss_excludes_the_halo_of_both_views():
    first, second = torch.zeros(1, 1, 16, 16), torch.zeros(1, 1, 16, 16)
    for tensor in (first, second):
        tensor[..., :2, :] = 8
        tensor[..., -2:, :] = 8
        tensor[..., :, :2] = 8
        tensor[..., :, -2:] = 8
    shift = torch.tensor([[1, -2]])
    assert shift_consistency_loss(first, second, shift, halo=2).item() == 0
    assert shift_consistency_loss(first, second, shift, halo=0).item() > 0


def test_loss_sends_finite_gradients_to_both_views():
    first = torch.zeros(1, 1, 16, 16, requires_grad=True)
    second = torch.ones(1, 1, 16, 16, requires_grad=True)
    loss = shift_consistency_loss(first, second, torch.tensor([[1, -2]]), halo=2)
    torch.testing.assert_close(loss, torch.sigmoid(torch.tensor(1.0)) - 0.5)
    loss.backward()
    for tensor in (first, second):
        assert torch.isfinite(tensor.grad).all() and torch.count_nonzero(tensor.grad) > 0


@pytest.mark.parametrize("shifts,halo", [(torch.tensor([[0.0, 1.0]]), 0),
                                       (torch.tensor([0, 1]), 0),
                                       (torch.tensor([[0, 1]]), -1),
                                       (torch.tensor([[0, 1]]), 8)])
def test_invalid_alignment_contract_fails(shifts, halo):
    with pytest.raises(ValueError):
        shift_consistency_loss(torch.zeros(1, 1, 16, 16), torch.zeros(1, 1, 16, 16), shifts, halo)


class TinyTrainModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, 1, bias=False)
        torch.nn.init.constant_(self.conv.weight, 0.1)
        self.bn = torch.nn.BatchNorm2d(1)
        self.dropout = torch.nn.Dropout(0.9)
        self.drop_path = DropPath(0.9)
        self.calls = 0

    def forward(self, image):
        self.calls += 1
        assert self.training and not self.bn.training and not self.dropout.training and not self.drop_path.training
        self.input_count = image.shape[0]
        mask = self.drop_path(self.dropout(self.bn(self.conv(image))))
        self.logits = mask.detach()
        return mask, mask.mean(dim=(2, 3))


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_training_supervises_both_views_and_preserves_bn_stats(weight):
    model = TinyTrainModel()
    original_weight = model.conv.weight.detach().clone()
    original_mean, original_var = model.bn.running_mean.clone(), model.bn.running_var.clone()
    batch = dict(image=torch.zeros(1, 3, 16, 16), image_shift=torch.ones(1, 3, 16, 16),
                 mask=torch.zeros(1, 1, 16, 16), mask_shift=torch.ones(1, 1, 16, 16),
                 label=torch.zeros(1), label_shift=torch.ones(1), shift=torch.tensor([[1, -2]]))
    calls = []

    def criterion(mask, cls, targets, labels, aux, edge):
        calls.append((targets.detach().clone(), labels.detach().clone()))
        loss = F.binary_cross_entropy_with_logits(mask, targets)
        return loss, dict(total=loss.detach().item(), pixel=loss.detach().item())

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    stats = train_one_epoch(model, [batch], criterion, optimizer, None, "cpu",
                            torch.amp.GradScaler("cpu", enabled=False),
                            shift_consistency_weight=weight, shift_consistency_halo=2)
    assert model.calls == 1 and model.input_count == 2 and len(calls) == 1
    torch.testing.assert_close(calls[0][0], torch.cat((batch["mask"], batch["mask_shift"])))
    torch.testing.assert_close(calls[0][1], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(model.bn.running_mean, original_mean, rtol=0, atol=0)
    torch.testing.assert_close(model.bn.running_var, original_var, rtol=0, atol=0)
    assert model.bn.num_batches_tracked.item() == 0
    assert model.bn.weight.requires_grad and model.bn.bias.requires_grad
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert not torch.equal(model.conv.weight, original_weight)
    if weight:
        consistency = shift_consistency_loss(model.logits[:1], model.logits[1:], batch["shift"], halo=2).item()
        assert consistency > 0 and stats["shift_consistency"] == pytest.approx(consistency)
        assert stats["total"] == pytest.approx(stats["pixel"] + weight * consistency)
    else:
        assert "shift_consistency" not in stats and stats["total"] == stats["pixel"]


def test_consistency_weight_rejects_unpaired_batch():
    model = TinyTrainModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="paired"):
        train_one_epoch(model, [dict(image=torch.zeros(1, 3, 16, 16))], None, optimizer, None, "cpu",
                        torch.amp.GradScaler("cpu", enabled=False), shift_consistency_weight=0.5)
    assert model.calls == 0
