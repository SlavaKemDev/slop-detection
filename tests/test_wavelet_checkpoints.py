from __future__ import annotations

import pytest
import torch

from aic.checkpoints import load_wavelet_fresh_init


class _Ema:
    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module


class _WaveletTarget(torch.nn.Linear):
    def __init__(self, *, detail_trainable: bool, detail_skip: bool = False) -> None:
        super().__init__(1, 1, bias=False)
        self.detail = torch.nn.Parameter(torch.zeros(1), requires_grad=detail_trainable)
        self.detail_skip = (torch.nn.Conv2d(9, 8, 1, bias=False)
                            if detail_skip else None)
        if self.detail_skip is not None:
            torch.nn.init.zeros_(self.detail_skip.weight)

    def detail_parameters(self):
        return [self.detail] + ([] if self.detail_skip is None else
                                list(self.detail_skip.parameters()))


def _wavelet_checkpoint(*, variant: str = "detail") -> dict:
    return {
        "architecture_version": 4,
        "args": {"architecture": "wavelet", "wavelet_variant": variant},
        "model": {"weight": torch.tensor([[3.0]])},
        "ema": {"weight": torch.tensor([[7.0]])},
        "optimizer": {"state": {"stale": 1}},
        "scheduler": {"last_epoch": 99},
        "scaler": {"scale": 65536.0},
        "history": [{"epoch": 99}],
        "epoch": 99,
    }


def test_wavelet_v4_fresh_init_loads_exact_model_and_ema() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    ema = _Ema(torch.nn.Linear(1, 1, bias=False))

    result = load_wavelet_fresh_init(
        model, ema, _wavelet_checkpoint(), wavelet_variant="detail"
    )

    assert result.mode == "exact-v4"
    assert model.weight.detach().item() == 3.0
    assert ema.module.weight.detach().item() == 7.0


def test_wavelet_v4_fresh_init_rejects_other_variant() -> None:
    model = torch.nn.Linear(1, 1, bias=False)

    with pytest.raises(ValueError, match="wavelet_variant"):
        load_wavelet_fresh_init(
            model, None, _wavelet_checkpoint(variant="ll_only"),
            wavelet_variant="detail",
        )


def test_wavelet_fresh_init_rejects_unknown_checkpoint_version() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    checkpoint = _wavelet_checkpoint()
    checkpoint["architecture_version"] = 5

    with pytest.raises(ValueError, match="architecture_version"):
        load_wavelet_fresh_init(model, None, checkpoint, wavelet_variant="detail")


def test_wavelet_v3_fresh_init_keeps_combined_adaptation_path() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    checkpoint = {
        "architecture_version": 3,
        "args": {"architecture": "combined"},
        "model": {"weight": torch.tensor([11.0])},
        "ema": {"weight": torch.tensor([13.0])},
    }
    calls: list[dict] = []

    def adapt(target, donor):
        calls.append({"target": target, "donor": donor})
        return {"adapted": True}

    result = load_wavelet_fresh_init(
        model, None, checkpoint, wavelet_variant="detail",
        adapt_combined_state=adapt,
    )

    assert result.mode == "adapt-v3"
    assert result.adaptation_report == {"adapted": True}
    assert calls == [{"target": model, "donor": checkpoint["ema"]}]


def test_wavelet_v4_fresh_init_requires_ema_state_when_ema_is_enabled() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    ema = _Ema(torch.nn.Linear(1, 1, bias=False))
    checkpoint = _wavelet_checkpoint()
    checkpoint["ema"] = None

    with pytest.raises(ValueError, match="EMA"):
        load_wavelet_fresh_init(model, ema, checkpoint, wavelet_variant="detail")


def test_wavelet_v4_fresh_init_rejects_target_detail_stem_mode_mismatch() -> None:
    model = _WaveletTarget(detail_trainable=False)
    checkpoint = _wavelet_checkpoint()
    checkpoint["model"] = model.state_dict()

    with pytest.raises(ValueError, match="detail stem"):
        load_wavelet_fresh_init(model, None, checkpoint, wavelet_variant="detail")


def test_wavelet_v4_to_v6_adds_only_zero_skip_for_model_and_ema() -> None:
    model = _WaveletTarget(detail_trainable=True, detail_skip=True)
    ema = _Ema(_WaveletTarget(detail_trainable=False, detail_skip=True))
    checkpoint = _wavelet_checkpoint()
    checkpoint["model"] = {"weight": torch.tensor([[3.0]]),
                           "detail": torch.tensor([2.0])}
    checkpoint["ema"] = {"weight": torch.tensor([[7.0]]),
                         "detail": torch.tensor([5.0])}
    result = load_wavelet_fresh_init(
        model, ema, checkpoint, wavelet_variant="detail", detail_skip=True
    )
    assert result.mode == "adapt-v4-detail-skip"
    assert model.weight.item() == 3.0 and model.detail.item() == 2.0
    assert ema.module.weight.item() == 7.0 and ema.module.detail.item() == 5.0
    assert torch.count_nonzero(model.detail_skip.weight) == 0
    assert torch.count_nonzero(ema.module.detail_skip.weight) == 0


def test_wavelet_v4_to_v6_rejects_any_unrelated_missing_target_key() -> None:
    model = _WaveletTarget(detail_trainable=True, detail_skip=True)
    checkpoint = _wavelet_checkpoint()
    checkpoint["model"] = {"weight": torch.tensor([[3.0]])}
    with pytest.raises(RuntimeError, match="detail"):
        load_wavelet_fresh_init(
            model, None, checkpoint, wavelet_variant="detail", detail_skip=True
        )


def test_wavelet_v6_exact_load_and_incompatible_directions() -> None:
    source = _WaveletTarget(detail_trainable=True, detail_skip=True)
    with torch.no_grad():
        source.weight.fill_(3.0)
        source.detail.fill_(5.0)
        source.detail_skip.weight.fill_(7.0)
    ema_source = _WaveletTarget(detail_trainable=True, detail_skip=True)
    with torch.no_grad():
        ema_source.weight.fill_(11.0)
        ema_source.detail.fill_(13.0)
        ema_source.detail_skip.weight.fill_(17.0)
    checkpoint = {"architecture_version": 6,
                  "args": {"architecture": "wavelet", "wavelet_variant": "detail",
                           "wavelet_detail_skip": True},
                  "model": source.state_dict(), "ema": ema_source.state_dict()}
    target = _WaveletTarget(detail_trainable=True, detail_skip=True)
    ema = _Ema(_WaveletTarget(detail_trainable=False, detail_skip=True))
    assert load_wavelet_fresh_init(
        target, ema, checkpoint, wavelet_variant="detail", detail_skip=True
    ).mode == "exact-v6"
    assert target.weight.item() == 3.0
    assert target.detail.item() == 5.0
    assert torch.all(target.detail_skip.weight == 7.0)
    assert ema.module.weight.item() == 11.0
    assert ema.module.detail.item() == 13.0
    assert torch.all(ema.module.detail_skip.weight == 17.0)
    plain = torch.nn.Linear(1, 1, bias=False)
    with pytest.raises(ValueError, match="detail skip"):
        load_wavelet_fresh_init(
            plain, None, checkpoint, wavelet_variant="detail", detail_skip=False
        )


def test_combined_v3_cannot_initialize_detail_skip() -> None:
    checkpoint = {"architecture_version": 3, "args": {"architecture": "combined"},
                  "model": {"weight": torch.tensor([[1.0]])}}
    with pytest.raises(ValueError, match="detail skip"):
        load_wavelet_fresh_init(
            _WaveletTarget(detail_trainable=True, detail_skip=True), None, checkpoint,
            wavelet_variant="detail", detail_skip=True,
            adapt_combined_state=lambda *_: {},
        )
