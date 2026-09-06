"""Fail-closed checkpoint loading contracts shared by training entry points."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch


WAVELET_ARCHITECTURE_VERSION = 4
WAVELET_DETAIL_SKIP_ARCHITECTURE_VERSION = 6
COMBINED_ARCHITECTURE_VERSION = 3


@dataclass(frozen=True)
class WaveletFreshInitResult:
    """Records which donor-loading path was used for a fresh Wavelet run."""

    mode: str
    adaptation_report: Any | None = None


def _require_mapping(checkpoint: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = checkpoint.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"checkpoint requires mapping '{key}'")
    return value


def load_wavelet_fresh_init(
    model: Any,
    ema: Any | None,
    checkpoint: Mapping[str, Any],
    *,
    wavelet_variant: str,
    detail_skip: bool = False,
    adapt_combined_state: Callable[[Any, Mapping[str, Any]], Any] | None = None,
) -> WaveletFreshInitResult:
    """Load a donor for ``wavelet --init-from`` without restoring run state.

    Version 4 is the plain Wavelet state and version 6 adds only the zero-init
    late-detail projection. Model and EMA are loaded independently. Version 3
    is the legacy combined donor and may only enter the existing plain-Wavelet
    adaptation path. Optimizer, scheduler, scaler, history and epoch are
    intentionally outside this function so a fresh init cannot inherit them.
    """
    version = checkpoint.get("architecture_version")
    donor_args = _require_mapping(checkpoint, "args")

    if version in (WAVELET_ARCHITECTURE_VERSION,
                   WAVELET_DETAIL_SKIP_ARCHITECTURE_VERSION):
        if donor_args.get("architecture") != "wavelet":
            raise ValueError("wavelet checkpoint has incompatible architecture")
        donor_variant = donor_args.get("wavelet_variant")
        if donor_variant != wavelet_variant:
            raise ValueError(
                "wavelet v4 checkpoint has incompatible wavelet_variant: "
                f"donor={donor_variant!r}, target={wavelet_variant!r}"
            )
        detail_parameters = getattr(model, "detail_parameters", None)
        if callable(detail_parameters):
            parameters = list(detail_parameters())
            expected_trainable = wavelet_variant == "detail"
            if not parameters or any(parameter.requires_grad != expected_trainable
                                     for parameter in parameters):
                raise ValueError(
                    "target wavelet detail stem is incompatible with "
                    f"wavelet_variant={wavelet_variant!r}"
                )
        donor_detail_skip = bool(donor_args.get("wavelet_detail_skip", False))
        if version == WAVELET_DETAIL_SKIP_ARCHITECTURE_VERSION:
            if not donor_detail_skip or not detail_skip:
                raise ValueError("wavelet v6 detail skip metadata/target mismatch")
        elif donor_detail_skip:
            raise ValueError("wavelet v4 checkpoint cannot declare detail skip")

        def load_state(target: Any, state: Mapping[str, Any], label: str) -> None:
            if version == WAVELET_ARCHITECTURE_VERSION and detail_skip:
                target_state = target.state_dict()
                new_keys = set(target_state) - set(state)
                unexpected = set(state) - set(target_state)
                if new_keys != {"detail_skip.weight"} or unexpected:
                    raise RuntimeError(
                        f"{label} v4->v6 mismatch: missing={sorted(new_keys)}, "
                        f"unexpected={sorted(unexpected)}"
                    )
                if torch.count_nonzero(target_state["detail_skip.weight"]).item() != 0:
                    raise RuntimeError(f"{label} detail_skip.weight must be zero initialized")
                merged = dict(state)
                merged["detail_skip.weight"] = target_state["detail_skip.weight"]
                target.load_state_dict(merged, strict=True)
            else:
                target.load_state_dict(state, strict=True)

        load_state(model, _require_mapping(checkpoint, "model"), "model")
        if ema is not None:
            ema_state = checkpoint.get("ema")
            if not isinstance(ema_state, Mapping):
                raise ValueError("wavelet fresh init with EMA requires checkpoint EMA state")
            load_state(ema.module, ema_state, "EMA")
        mode = ("exact-v6" if version == WAVELET_DETAIL_SKIP_ARCHITECTURE_VERSION
                else "adapt-v4-detail-skip" if detail_skip else "exact-v4")
        return WaveletFreshInitResult(mode=mode)

    if version == COMBINED_ARCHITECTURE_VERSION:
        if detail_skip:
            raise ValueError("combined v3 cannot initialize wavelet detail skip")
        if donor_args.get("architecture") != "combined":
            raise ValueError("combined v3 checkpoint has incompatible architecture")
        if adapt_combined_state is None:
            from .wavelet import adapt_combined_state as adapt
        else:
            adapt = adapt_combined_state
        state = (checkpoint.get("ema") or checkpoint.get("model") or
                 checkpoint.get("state_dict") or checkpoint)
        if not isinstance(state, Mapping):
            raise ValueError("combined v3 checkpoint has no loadable donor state")
        return WaveletFreshInitResult(
            mode="adapt-v3", adaptation_report=adapt(model, state)
        )

    raise ValueError(
        "unsupported wavelet --init-from architecture_version "
        f"{version!r}; expected {COMBINED_ARCHITECTURE_VERSION}, "
        f"{WAVELET_ARCHITECTURE_VERSION}, or "
        f"{WAVELET_DETAIL_SKIP_ARCHITECTURE_VERSION}"
    )
