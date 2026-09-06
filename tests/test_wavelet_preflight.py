from __future__ import annotations

import pytest

from aic.preflight import run_bounded_detail_attempts


def test_retries_scaler_backoff_then_accepts_real_detail_update() -> None:
    outcomes = iter([
        {
            "detail_gradient_finite": True,
            "detail_gradient_l1": 3.0,
            "detail_update_l1": 0.0,
            "optimizer_step_skipped": True,
        },
        {
            "detail_gradient_finite": True,
            "detail_gradient_l1": 0.5,
            "detail_update_l1": 0.1,
            "optimizer_step_skipped": False,
        },
    ])

    result = run_bounded_detail_attempts(lambda: next(outcomes), max_attempts=2)

    assert result["attempts"] == 2
    assert result["retries"] == 1
    assert result["detail_gradient_l1"] == 0.5
    assert result["detail_update_l1"] == 0.1


def test_rejects_zero_update_without_scaler_skip() -> None:
    with pytest.raises(RuntimeError, match="zero update without scaler skip"):
        run_bounded_detail_attempts(
            lambda: {
                "detail_gradient_finite": True,
                "detail_gradient_l1": 0.5,
                "detail_update_l1": 0.0,
                "optimizer_step_skipped": False,
            },
            max_attempts=2,
        )


def test_rejects_exhausted_scaler_backoffs() -> None:
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        run_bounded_detail_attempts(
            lambda: {
                "detail_gradient_finite": False,
                "detail_gradient_l1": float("inf"),
                "detail_update_l1": 0.0,
                "optimizer_step_skipped": True,
            },
            max_attempts=2,
        )
