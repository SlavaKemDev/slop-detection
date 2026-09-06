from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest
import torch


def value(arguments: list[str], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def parsed(monkeypatch: pytest.MonkeyPatch, arm: str) -> dict:
    from continuation_experiment import experiment_arguments

    arguments = experiment_arguments(arm)
    names = {
        "run_name", "out", "log_dir", "architecture", "size", "forensic_size",
        "augmentation_size", "data", "mask_data", "index", "encoder", "encoder_weights",
        "batch_size", "epochs", "epoch_samples", "lr", "encoder_lr_scale",
        "detail_lr_scale", "weight_decay", "lr_schedule", "warmup_ratio", "ema_decay",
        "seed", "sampler_seed", "val_ratio", "neg_fraction", "num_workers", "small_boost", "aug_preset",
        "bce_weight", "dice_weight", "cls_weight", "lovasz_weight", "aux_weight",
        "edge_weight", "negative_area_weight", "negative_area_target", "boundary_radius",
        "init_from", "wavelet_variant",
    }
    result = {name: None for name in names}
    for name in names:
        flag = "--" + name.replace("_", "-")
        if flag in arguments:
            result[name] = arguments[arguments.index(flag) + 1]
    numeric = {
        "size": int, "forensic_size": int, "augmentation_size": int, "batch_size": int,
        "epochs": int, "epoch_samples": int, "num_workers": int, "seed": int, "sampler_seed": int,
        "boundary_radius": int, "lr": float, "encoder_lr_scale": float,
        "detail_lr_scale": float, "weight_decay": float, "warmup_ratio": float,
        "ema_decay": float, "val_ratio": float, "neg_fraction": float, "small_boost": float,
        "bce_weight": float, "dice_weight": float, "cls_weight": float,
        "lovasz_weight": float, "aux_weight": float, "edge_weight": float,
        "negative_area_weight": float, "negative_area_target": float,
    }
    for name, convert in numeric.items():
        if result[name] is not None:
            result[name] = convert(result[name])
    start = arguments.index("--decoder-channels") + 1
    result["decoder_channels"] = [int(item) for item in arguments[start:start + 5]]
    result.update({
        "decoder_attention": "none" if "--no-decoder-attention" in arguments else None,
        "auto_data": "--no-auto-data" not in arguments,
        "channels_last": "--channels-last" in arguments,
        "comet": "--no-comet" not in arguments,
        "positive_only_mask_loss": "--positive-only-mask-loss" in arguments,
        "soft_mask": "--soft-mask" in arguments,
        "eval_before_train": "--eval-before-train" in arguments,
        "wavelet_detail_skip": "--wavelet-detail-skip" in arguments,
        "resume": None,
    })
    return result


@pytest.mark.parametrize(
    ("arm", "run_name", "architecture", "size", "forensic_size"),
    [
        ("combined", "v5_combined_ep12_native_4x50k", "combined", 576, 576),
        ("wavelet", "v5_wavelet_control_e4_native_4x50k", "wavelet", 1024, None),
    ],
)
def test_exact_continuation_arguments(
    monkeypatch: pytest.MonkeyPatch,
    arm: str,
    run_name: str,
    architecture: str,
    size: int,
    forensic_size: int | None,
) -> None:
    config = parsed(monkeypatch, arm)
    assert config["run_name"] == run_name
    assert config["out"] == f"/scratch/ws/aaturevich-aic/runs/{run_name}"
    assert config["log_dir"] == f"/scratch/ws/aaturevich-aic/logs/{run_name}"
    assert config["architecture"] == architecture
    assert config["size"] == size
    assert config["forensic_size"] == forensic_size
    assert config["augmentation_size"] == 1024
    assert config["data"] == "/scratch/ws/aaturevich-aic/data_native"
    assert config["mask_data"] == "/scratch/ws/aaturevich-aic/data"
    assert config["index"] == "/scratch/ws/aaturevich-aic/work/meta/train_full.csv"
    assert config["auto_data"] is False
    assert config["encoder"] == "tu-maxvit_tiny_tf_512.in1k"
    assert config["encoder_weights"] == "none"
    assert config["decoder_channels"] == [128, 64, 32, 16, 8]
    assert config["decoder_attention"] == "none"
    assert config["batch_size"] == 12
    assert config["epochs"] == 4
    assert config["epoch_samples"] == 50000
    assert config["lr"] == 1.5e-5
    assert config["encoder_lr_scale"] == 1
    assert config["detail_lr_scale"] == 10
    assert config["weight_decay"] == .01
    assert config["lr_schedule"] == "constant"
    assert config["warmup_ratio"] == 0
    assert config["ema_decay"] == .999
    assert config["seed"] == 42
    assert config["sampler_seed"] == 43
    assert config["val_ratio"] == .06
    assert config["neg_fraction"] == .1
    assert config["num_workers"] == 8
    assert config["channels_last"] is True
    assert config["small_boost"] == 0
    assert config["aug_preset"] == "mild_freq"
    assert config["comet"] is False
    assert config["bce_weight"] == 1
    assert config["dice_weight"] == 1
    assert config["cls_weight"] == .5
    assert config["lovasz_weight"] == .5
    assert config["aux_weight"] == .25
    assert config["edge_weight"] == .2
    assert config["negative_area_weight"] == .1
    assert config["negative_area_target"] == .005
    assert config["boundary_radius"] == 2
    assert config["positive_only_mask_loss"] is True
    assert config["soft_mask"] is True
    assert config["eval_before_train"] is True
    assert config["resume"] is None
    assert config["init_from"].endswith(f"runtime/{run_name}.selected_ema_init.pth")
    assert config["wavelet_detail_skip"] is False
    if arm == "wavelet":
        assert config["wavelet_variant"] == "detail"


def test_donor_contracts_are_exact() -> None:
    from continuation_experiment import DONORS

    assert DONORS == {
        "combined": {
            "path": "/scratch/ws/aaturevich-aic/slop-detection/checkpoints/maxvit576-combined/base/last.pth",
            "sha256": "f558395a4a45d65172df76a714d23eb592bf1a09b4674e9e1164936d00b94478",
            "epoch": 12,
            "architecture": "combined",
            "architecture_version": 3,
        },
        "wavelet": {
            "path": "/scratch/ws/aaturevich-aic/runs/v5_wavelet_native_control_4x50k/best.pth",
            "sha256": "2388af0e5851525209b176f622f89efe87593c5239f4e7fc55b06e637168ed14",
            "epoch": 4,
            "architecture": "wavelet",
            "architecture_version": 4,
        },
    }


def fake_checkpoint(architecture: str, version: int, epoch: int) -> dict:
    args = {"architecture": architecture}
    if architecture == "wavelet":
        args.update(wavelet_variant="detail", wavelet_detail_skip=False)
    return {
        "architecture_version": version,
        "args": args,
        "epoch": epoch,
        "model": {"weight": torch.tensor([1.0])},
        "ema": {"weight": torch.tensor([2.0])},
        "optimizer": {"inherited": True},
        "scheduler": {"inherited": True},
        "scaler": {"inherited": True},
        "history": [{"old": True}],
    }


@pytest.mark.parametrize("architecture,version,epoch", [("combined", 3, 12), ("wavelet", 4, 4)])
def test_compact_init_copies_selected_ema_to_both_states_without_run_state(
    tmp_path: Path, architecture: str, version: int, epoch: int
) -> None:
    from continuation_experiment import prepare_selected_ema_checkpoint, sha256

    donor = tmp_path / "donor.pth"
    derived = tmp_path / "derived.pth"
    torch.save(fake_checkpoint(architecture, version, epoch), donor)
    original_sha = sha256(donor)
    result = prepare_selected_ema_checkpoint(
        donor,
        derived,
        expected_sha=original_sha,
        expected_epoch=epoch,
        expected_architecture=architecture,
        expected_architecture_version=version,
    )
    compact = torch.load(derived, map_location="cpu", weights_only=False)
    assert set(compact) == {
        "architecture_version", "args", "model", "ema", "selected_ema_provenance"
    }
    assert torch.equal(compact["model"]["weight"], torch.tensor([2.0]))
    assert torch.equal(compact["ema"]["weight"], torch.tensor([2.0]))
    assert compact["model"]["weight"].data_ptr() != compact["ema"]["weight"].data_ptr()
    assert compact["selected_ema_provenance"] == {
        "original_donor": str(donor),
        "original_sha256": original_sha,
        "original_epoch": epoch,
        "selected_state": "ema",
        "fresh_init": True,
        "run_state_copied": False,
    }
    assert result == {"path": str(derived), "sha256": sha256(derived)}


def test_compact_init_rejects_provenance_mismatch_and_existing_output(tmp_path: Path) -> None:
    from continuation_experiment import prepare_selected_ema_checkpoint, sha256

    donor = tmp_path / "donor.pth"
    derived = tmp_path / "derived.pth"
    torch.save(fake_checkpoint("combined", 3, 12), donor)
    with pytest.raises(ValueError, match="donor hash mismatch"):
        prepare_selected_ema_checkpoint(
            donor, derived, expected_sha="0" * 64, expected_epoch=12,
            expected_architecture="combined", expected_architecture_version=3,
        )
    derived.write_bytes(b"do not overwrite")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_selected_ema_checkpoint(
            donor, derived, expected_sha=sha256(donor), expected_epoch=12,
            expected_architecture="combined", expected_architecture_version=3,
        )
    assert derived.read_bytes() == b"do not overwrite"


def valid_gate() -> dict:
    return {
        "manifest_sha256": "manifest",
        "gpu": "Tesla V100-SXM2-32GB",
        "arm": "combined",
        "donor_sha256": "a" * 64,
        "derived_init_sha256": "b" * 64,
        "gflops": 98.8,
        "fp16_ms": 49.9,
        "finite_step": True,
        "model_zero_step_selected_ema_equal": True,
        "ema_zero_step_selected_ema_equal": True,
        "model_ema_outputs_equal": True,
        "paired_inputs_equal": True,
        "input_finite": True,
        "fresh_optimizer_scaler_scheduler": True,
        "preflight_model_discarded_before_training": True,
        "postprocess_ms": 1.0,
        "postprocess_p95_ms": 2.0,
        "status": "completed",
    }


def test_resource_gate_rejects_wrong_identity_limits_and_parity() -> None:
    from continuation_experiment import validate_gate

    gate = valid_gate()
    validate_gate(gate, arm="combined", manifest_sha="manifest",
                  donor_sha="a" * 64, derived_sha="b" * 64)
    mutations = [
        ("manifest_sha256", "old"), ("gpu", "A100"), ("arm", "wavelet"),
        ("donor_sha256", "wrong"), ("derived_init_sha256", "wrong"),
        ("gflops", 100.01), ("fp16_ms", 50.01), ("fp16_ms", float("nan")),
        ("finite_step", False), ("model_zero_step_selected_ema_equal", False),
        ("ema_zero_step_selected_ema_equal", False), ("model_ema_outputs_equal", False),
        ("paired_inputs_equal", False), ("input_finite", False),
        ("fresh_optimizer_scaler_scheduler", False),
        ("preflight_model_discarded_before_training", False),
        ("postprocess_ms", float("nan")), ("postprocess_p95_ms", -1.0),
        ("status", "failed"),
    ]
    for field, replacement in mutations:
        bad = copy.deepcopy(gate)
        bad[field] = replacement
        with pytest.raises(ValueError):
            validate_gate(bad, arm="combined", manifest_sha="manifest",
                          donor_sha="a" * 64, derived_sha="b" * 64)


def test_all_runtime_targets_are_refused_before_preflight(tmp_path: Path) -> None:
    from continuation_experiment import refuse_existing_targets

    targets = [tmp_path / name for name in ("run", "logs", "gate.json", "init.pth")]
    refuse_existing_targets(targets)
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("owned")
        with pytest.raises(FileExistsError, match="refusing to reuse"):
            refuse_existing_targets(targets)
        target.unlink()
