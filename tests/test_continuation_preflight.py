from __future__ import annotations

import torch


def test_state_dict_parity_checks_keys_values_and_finiteness() -> None:
    from continuation_preflight import state_dicts_equal

    reference = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    assert state_dicts_equal(reference, {key: value.clone() for key, value in reference.items()})
    assert not state_dicts_equal(reference, {"a": torch.tensor([1.0])})
    assert not state_dicts_equal(reference, {"a": torch.tensor([1.0]), "b": torch.tensor([3.0])})
    assert not state_dicts_equal({"a": torch.tensor([float("nan")])},
                                 {"a": torch.tensor([float("nan")])})


def test_report_reservation_is_exclusive_and_preserves_failure(tmp_path) -> None:
    import json
    import pytest
    from continuation_preflight import run_with_report

    path = tmp_path / "gate.json"

    def fail(report: dict) -> None:
        report["arm"] = "combined"
        raise ValueError("bad donor")

    with pytest.raises(ValueError, match="bad donor"):
        run_with_report(path, fail)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert saved["arm"] == "combined"
    assert saved["error"] == "ValueError: bad donor"
    with pytest.raises(FileExistsError):
        run_with_report(path, lambda report: None)
