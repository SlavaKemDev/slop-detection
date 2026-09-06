import copy
import random
import sys

import numpy as np
import pytest
import torch


def parsed(monkeypatch, arm):
    from native_experiment import experiment_arguments
    from aic.train import parse_args
    monkeypatch.setattr(sys, "argv", ["train", *experiment_arguments(arm)])
    return vars(parse_args())


def test_paired_launches_change_only_forensic_resolution_and_output_names(monkeypatch):
    low, high = parsed(monkeypatch, "forensic576"), parsed(monkeypatch, "forensic1024")
    assert low["forensic_size"] == 576 and high["forensic_size"] == 1024
    assert low["size"] == 576 and low["augmentation_size"] == 1024
    assert low["epoch_samples"] == 25000 and low["epochs"] == 1
    assert low["train_groups_file"] is None and low["limit_train"] is None
    assert low["eval_before_train"] is True
    for key in ("forensic_size", "run_name", "out", "log_dir"):
        low.pop(key)
        high.pop(key)
    assert low == high
    assert low["lr_schedule"] == "constant" and low["warmup_ratio"] == 0
    assert low["lr"] == 1.5e-5
    assert low["train_data"] is None and low["val_data"] is None
    assert low["data"].endswith("/data_native")


def test_full_wavelet_uses_full_pool_and_exact_wavelet_donor(monkeypatch):
    config = parsed(monkeypatch, "wavelet")
    assert config["architecture"] == "wavelet" and config["size"] == 1024
    assert config["train_groups_file"] is None and config["limit_train"] is None
    assert config["epoch_samples"] == 50000 and config["epochs"] == 2
    assert config["init_from"].endswith("/v5_wavelet_detail_half_native/best.pth")
    assert config["resume"] is None and config["forensic_size"] is None


def test_gate_rejects_wrong_code_donor_and_resource_failures():
    from native_experiment import DONOR_SHA, validate_gate
    record = {"manifest_sha256": "code", "arms": {"forensic1024": {
        "passed": True, "gflops": 99.0, "fp16_ms": 30.0,
        "donor_sha256": DONOR_SHA["forensic1024"],
        "finite_step": True, "paired_inputs_equal": True}}}
    validate_gate(record, "forensic1024", "code")
    for field, value in [("gflops", 100.01), ("fp16_ms", 50.01),
                          ("fp16_ms", float("nan")), ("finite_step", False),
                          ("paired_inputs_equal", False), ("donor_sha256", "wrong")]:
        bad = copy.deepcopy(record)
        bad["arms"]["forensic1024"][field] = value
        with pytest.raises(ValueError):
            validate_gate(bad, "forensic1024", "code")
    with pytest.raises(ValueError):
        validate_gate(record, "forensic1024", "other-code")


def test_initial_evaluation_cannot_change_training_random_sequence():
    from aic.engine import preserved_rng
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    expected = (random.random(), np.random.rand(), torch.rand(2))
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    with pytest.raises(RuntimeError):
        with preserved_rng():
            random.random()
            np.random.rand(10)
            torch.rand(20)
            raise RuntimeError("validation failed")
    actual = (random.random(), np.random.rand(), torch.rand(2))
    assert actual[0] == expected[0] and actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])


def test_launch_rejects_changed_data_metadata_even_with_valid_model_gate(tmp_path):
    import hashlib
    from native_experiment import validate_input_provenance
    paths = {"index_sha256": "work/meta/train_full.csv",
             "native_manifest_sha256": "data_native.manifest.json",
             "native_health_sha256": "data_native.health.json"}
    report = {}
    for key, name in paths.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        report[key] = hashlib.sha256(name.encode()).hexdigest()
    validate_input_provenance(report, tmp_path)
    for key, name in paths.items():
        (tmp_path / name).write_bytes(b"changed")
        with pytest.raises(ValueError, match="data provenance"):
            validate_input_provenance(report, tmp_path)
        (tmp_path / name).write_bytes(name.encode())
