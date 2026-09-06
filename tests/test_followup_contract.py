import copy
from pathlib import Path

import pytest


def matrix():
    return {"schema_version": 1, "donor_path": "/scratch/ws/aaturevich-aic/runs/frozen/best.pth",
            "donor_sha256": "a" * 64, "donor_initial_aic": .94}


def gate():
    result = {"donor_sha256": "a" * 64, "gflops": 76., "fp16_ms": 30.,
              "postprocess_ms": 1., "postprocess_p95_ms": 2.,
              "finite_step": True, "passed": True,
              "model_zero_step_equal": True, "ema_zero_step_equal": True,
              "rng_equal": True, "skip_updated": True}
    return {"manifest_sha256": "code", "gpu": "Tesla V100-SXM2-32GB",
            "arms": {"control": dict(result), "skip": dict(result)}}


def test_arm_configs_share_donor_steps_and_recipe():
    from followup_experiment import experiment_arguments
    commands = {arm: experiment_arguments(arm, matrix()) for arm in ("control", "small", "skip")}
    def value(command, flag):
        return command[command.index(flag) + 1]
    for command in commands.values():
        expected = {"--size": "1024", "--batch-size": "12", "--seed": "42", "--lr": "1.5e-5",
                    "--encoder-lr-scale": "1", "--detail-lr-scale": "10", "--weight-decay": "0.01",
                    "--warmup-ratio": "0", "--ema-decay": "0.999", "--aug-preset": "mild_freq",
                    "--neg-fraction": "0.1", "--val-ratio": "0.06", "--num-workers": "8",
                    "--bce-weight": "1", "--dice-weight": "1", "--cls-weight": "0.5",
                    "--lovasz-weight": "0.5", "--aux-weight": "0.25", "--edge-weight": "0.2",
                    "--negative-area-weight": "0.1", "--boundary-radius": "2",
                    "--architecture": "wavelet", "--encoder": "tu-maxvit_tiny_tf_512.in1k",
                    "--encoder-weights": "none"}
        for flag, wanted in expected.items():
            assert value(command, flag) == wanted
        for flag in ("--soft-mask", "--positive-only-mask-loss", "--channels-last",
                     "--no-auto-data", "--no-decoder-attention", "--no-comet"):
            assert flag in command
        i = command.index("--decoder-channels")
        assert command[i + 1:i + 6] == ["128", "64", "32", "16", "8"]
        assert value(command, "--data").replace("\\", "/").endswith("/data_native")
        assert value(command, "--mask-data").replace("\\", "/").endswith("/data")
        assert value(command, "--index").replace("\\", "/").endswith("/work/meta/train_full.csv")
        for forbidden in ("--limit-train", "--train-groups-file", "--resume", "--init-relaxed"):
            assert forbidden not in command
        assert value(command, "--epochs") == "4"
        assert value(command, "--epoch-samples") == "50000"
        assert value(command, "--lr-schedule") == "constant"
        assert value(command, "--init-from") == matrix()["donor_path"]
        assert value(command, "--negative-area-target") == "0.005"
        assert "--eval-before-train" in command
    assert value(commands["small"], "--small-boost") == "0.5"
    assert value(commands["control"], "--small-boost") == "0"
    assert value(commands["skip"], "--small-boost") == "0"
    assert "--wavelet-detail-skip" in commands["skip"]
    assert "--wavelet-detail-skip" not in commands["small"]
    assert "--wavelet-detail-skip" not in commands["control"]
    normalized = []
    for command in commands.values():
        clean = list(command)
        for flag in ("--out", "--log-dir", "--run-name", "--small-boost"):
            i = clean.index(flag)
            del clean[i:i + 2]
        if "--wavelet-detail-skip" in clean:
            clean.remove("--wavelet-detail-skip")
        normalized.append(clean)
    assert normalized[0] == normalized[1] == normalized[2]


@pytest.mark.parametrize("field,value", [("donor_sha256", "bad"), ("donor_path", "../best.pth"),
    ("donor_initial_aic", float("nan")), ("schema_version", 2)])
def test_invalid_donor_contract_is_rejected(field, value):
    from followup_experiment import validate_matrix
    bad = matrix()
    bad[field] = value
    with pytest.raises(ValueError):
        validate_matrix(bad)


def test_gate_requires_current_code_donor_hardware_and_both_states():
    from followup_experiment import validate_gate
    report = gate()
    validate_gate(report, "small", "code", matrix())
    validate_gate(report, "skip", "code", matrix())
    for key, value in (("gflops", 100.01), ("fp16_ms", 50.01), ("gflops", float("nan")),
        ("finite_step", False), ("passed", False), ("donor_sha256", "wrong"),
        ("model_zero_step_equal", False), ("ema_zero_step_equal", False),
        ("rng_equal", False), ("skip_updated", False), ("postprocess_ms", float("nan")),
        ("postprocess_p95_ms", -1.)):
        bad = copy.deepcopy(report)
        bad["arms"]["skip"][key] = value
        with pytest.raises(ValueError):
            validate_gate(bad, "skip", "code", matrix())
    for key, value in (("manifest_sha256", "old"), ("gpu", "A100")):
        bad = copy.deepcopy(report)
        bad[key] = value
        with pytest.raises(ValueError):
            validate_gate(bad, "control", "code", matrix())


def test_existing_output_is_never_overwritten(tmp_path):
    from followup_experiment import reserve_output
    out = tmp_path / "run"
    reserve_output(out, {"test": 1})
    assert (out / "launch_provenance.json").is_file()
    with pytest.raises(FileExistsError):
        reserve_output(out, {"test": 2})
    assert '"test": 1' in (out / "launch_provenance.json").read_text()


def test_existing_log_directory_is_never_reused(tmp_path):
    from followup_experiment import reserve_output
    log = tmp_path / "logs"
    log.mkdir()
    with pytest.raises(FileExistsError):
        reserve_output(tmp_path / "run", {"test": 1}, log_dir=log)
    assert not (tmp_path / "run").exists()
    fresh = tmp_path / "fresh_logs"
    reserve_output(tmp_path / "fresh_run", {"test": 2}, log_dir=fresh)
    assert fresh.is_dir()
