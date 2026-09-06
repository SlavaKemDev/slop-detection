import pytest
import torch


def test_zero_step_comparison_checks_every_output_and_finiteness():
    from followup_preflight import identical_outputs
    outputs = (torch.tensor([1., 2.]), torch.tensor([.5]))
    assert identical_outputs(outputs, tuple(t.clone() for t in outputs))
    assert not identical_outputs(outputs, (outputs[0], torch.tensor([.6])))
    assert not identical_outputs(outputs, (outputs[0],))
    assert not identical_outputs((torch.tensor([float("nan")]),), (torch.tensor([float("nan")]),))


def test_rng_comparison_includes_cpu_and_cuda_states():
    from followup_preflight import identical_rng
    state = (torch.tensor([1, 2]), torch.tensor([3, 4]))
    assert identical_rng(state, tuple(t.clone() for t in state))
    assert not identical_rng(state, (state[0], torch.tensor([0, 4])))


def test_report_reservation_is_exclusive_and_records_preparation_failure(tmp_path):
    import json
    from followup_preflight import run_with_report
    path = tmp_path / "gate.json"
    def fail(report):
        raise ValueError("bad donor")
    with pytest.raises(ValueError, match="bad donor"):
        run_with_report(path, fail)
    assert json.loads(path.read_text())["error"] == "ValueError: bad donor"
    with pytest.raises(FileExistsError):
        run_with_report(path, lambda report: report.update(passed=True))


def test_postprocess_timing_is_separate_from_forward_and_uses_original_size():
    import numpy as np
    from followup_preflight import postprocess_timing
    result = postprocess_timing(np.ones((8, 8), dtype=np.float32), (7, 13), repeats=2)
    assert result["postprocess_ms"] >= 0
    assert result["postprocess_shape"] == [7, 13]
    assert "excludes" in result["postprocess_scope"]


def test_preflight_passes_skip_contract_to_real_loader_for_both_states():
    from types import SimpleNamespace
    from followup_preflight import initialize_from_donor
    model = torch.nn.Module()
    model.register_parameter("base", torch.nn.Parameter(torch.zeros(1)))
    model.detail_skip = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.detail_skip.weight)
    import copy
    ema = SimpleNamespace(module=copy.deepcopy(model))
    checkpoint = {"architecture_version": 4,
        "args": {"architecture": "wavelet", "wavelet_variant": "detail"},
        "model": {"base": torch.tensor([1.])}, "ema": {"base": torch.tensor([2.])}}
    result = initialize_from_donor(model, ema, checkpoint, detail_skip=True)
    assert result.mode == "adapt-v4-detail-skip"
    assert model.base.item() == 1. and ema.module.base.item() == 2.
    assert not model.detail_skip.weight.count_nonzero()
