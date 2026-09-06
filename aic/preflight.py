"""Small, dependency-free contracts shared by production preflight checks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def run_bounded_detail_attempts(
    run_attempt: Callable[[], dict[str, Any]], *, max_attempts: int,
) -> dict[str, Any]:
    """Retry AMP backoff attempts, but accept only a real detail-weight update."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")

    history = []
    for attempt in range(1, max_attempts + 1):
        result = run_attempt()
        history.append(result)
        gradient_finite = bool(result["detail_gradient_finite"])
        gradient_l1 = float(result["detail_gradient_l1"])
        update_l1 = float(result["detail_update_l1"])
        skipped = bool(result["optimizer_step_skipped"])

        if gradient_finite and gradient_l1 > 0 and update_l1 > 0 and not skipped:
            return {**result, "attempts": attempt, "retries": attempt - 1,
                    "attempt_history": history}
        if not gradient_finite or skipped:
            continue
        if gradient_l1 <= 0:
            raise RuntimeError("detail gradient is zero after unscale without scaler skip")
        raise RuntimeError("detail tensor had zero update without scaler skip")

    last = history[-1]
    raise RuntimeError(
        f"detail step did not become finite and update after {max_attempts} attempts: "
        f"last={last}"
    )
