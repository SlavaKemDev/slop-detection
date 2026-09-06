"""Fail-closed wrappers for the two approved four-epoch continuations."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
import subprocess
import sys

import torch

from native_experiment import validate_input_provenance


WORKSPACE = "/scratch/ws/aaturevich-aic"
BUNDLE_ROOT = f"{WORKSPACE}/work/v5_day_continuations_20260905_r1"
RUNTIME_ROOT = f"{BUNDLE_ROOT}/runtime"
RUN_NAMES = {
    "combined": "v5_combined_ep12_native_4x50k",
    "wavelet": "v5_wavelet_control_e4_native_4x50k",
}
DONORS = {
    "combined": {
        "path": f"{WORKSPACE}/slop-detection/checkpoints/maxvit576-combined/base/last.pth",
        "sha256": "f558395a4a45d65172df76a714d23eb592bf1a09b4674e9e1164936d00b94478",
        "epoch": 12,
        "architecture": "combined",
        "architecture_version": 3,
    },
    "wavelet": {
        "path": f"{WORKSPACE}/runs/v5_wavelet_native_control_4x50k/best.pth",
        "sha256": "2388af0e5851525209b176f622f89efe87593c5239f4e7fc55b06e637168ed14",
        "epoch": 4,
        "architecture": "wavelet",
        "architecture_version": 4,
    },
}
REFERENCE_BASELINES = {
    "combined": {
        "common_050_080": 0.948218483609482,
        "scope": "foreign evaluator; paired-view equality is not assumed",
    },
    "wavelet": {
        "common_050_080": 0.9437203860849446,
        "tuned": 0.9440159565587231,
        "scope": "same native full validation",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def init_path(arm: str) -> str:
    return f"{RUNTIME_ROOT}/{RUN_NAMES[arm]}.selected_ema_init.pth"


def gate_path(arm: str) -> str:
    return f"{RUNTIME_ROOT}/{RUN_NAMES[arm]}.resource_gate.json"


def experiment_arguments(arm: str) -> list[str]:
    if arm not in RUN_NAMES:
        raise ValueError(f"unknown continuation arm: {arm}")
    wavelet = arm == "wavelet"
    name = RUN_NAMES[arm]
    arguments = [
        "--data", f"{WORKSPACE}/data_native",
        "--mask-data", f"{WORKSPACE}/data",
        "--index", f"{WORKSPACE}/work/meta/train_full.csv",
        "--no-auto-data",
        "--out", f"{WORKSPACE}/runs/{name}",
        "--log-dir", f"{WORKSPACE}/logs/{name}",
        "--run-name", name,
        "--architecture", "wavelet" if wavelet else "combined",
        "--encoder", "tu-maxvit_tiny_tf_512.in1k",
        "--encoder-weights", "none",
        "--decoder-channels", "128", "64", "32", "16", "8",
        "--no-decoder-attention",
        "--size", "1024" if wavelet else "576",
        "--augmentation-size", "1024",
        "--epochs", "4",
        "--epoch-samples", "50000",
        "--batch-size", "12",
        "--lr", "1.5e-5",
        "--encoder-lr-scale", "1",
        "--detail-lr-scale", "10",
        "--weight-decay", "0.01",
        "--lr-schedule", "constant",
        "--warmup-ratio", "0",
        "--num-workers", "8",
        "--seed", "42",
        "--sampler-seed", "43",
        "--neg-fraction", "0.1",
        "--val-ratio", "0.06",
        "--bce-weight", "1",
        "--dice-weight", "1",
        "--cls-weight", "0.5",
        "--lovasz-weight", "0.5",
        "--aux-weight", "0.25",
        "--edge-weight", "0.2",
        "--negative-area-weight", "0.1",
        "--negative-area-target", "0.005",
        "--boundary-radius", "2",
        "--positive-only-mask-loss",
        "--soft-mask",
        "--aug-preset", "mild_freq",
        "--channels-last",
        "--small-boost", "0",
        "--ema-decay", "0.999",
        "--init-from", init_path(arm),
        "--eval-before-train",
        "--no-comet",
        "--comet-samples-per-class", "0",
    ]
    if wavelet:
        arguments += ["--wavelet-variant", "detail"]
    else:
        arguments += ["--forensic-size", "576"]
    return arguments


def refuse_existing_targets(targets: Iterable[Path]) -> None:
    for target in targets:
        if target.exists():
            raise FileExistsError(f"refusing to reuse output: {target}")


def _require_mapping(checkpoint: Mapping, key: str) -> Mapping:
    value = checkpoint.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"donor requires mapping '{key}'")
    return value


def prepare_selected_ema_checkpoint(
    donor: Path,
    derived: Path,
    *,
    expected_sha: str,
    expected_epoch: int,
    expected_architecture: str,
    expected_architecture_version: int,
    allow_legacy_combined_metadata: bool = False,
) -> dict[str, str]:
    """Create a compact fresh-init checkpoint with selected EMA in both states."""
    if derived.exists():
        raise FileExistsError(f"refusing to overwrite derived init: {derived}")
    actual_sha = sha256(donor)
    if actual_sha != expected_sha:
        raise ValueError(f"donor hash mismatch: expected {expected_sha}, got {actual_sha}")
    checkpoint = torch.load(donor, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("donor checkpoint must be a mapping")
    args = _require_mapping(checkpoint, "args")
    if checkpoint.get("epoch") != expected_epoch:
        raise ValueError(f"donor epoch mismatch: expected {expected_epoch}, got {checkpoint.get('epoch')}")
    if checkpoint.get("architecture_version") != expected_architecture_version:
        raise ValueError("donor architecture version mismatch")
    legacy_combined = (
        allow_legacy_combined_metadata
        and "architecture" not in args
        and expected_architecture == "combined"
        and expected_architecture_version == 3
    )
    if args.get("architecture") != expected_architecture and not legacy_combined:
        raise ValueError("donor architecture mismatch")
    if expected_architecture == "wavelet":
        if args.get("wavelet_variant") != "detail" or args.get("wavelet_detail_skip", False):
            raise ValueError("wavelet donor must be detail variant with detail skip disabled")
    selected_ema = _require_mapping(checkpoint, "ema")
    derived.parent.mkdir(parents=True, exist_ok=True)
    compact = {
        "architecture_version": expected_architecture_version,
        "args": copy.deepcopy(dict(args)),
        "model": copy.deepcopy(dict(selected_ema)),
        "ema": copy.deepcopy(dict(selected_ema)),
        "selected_ema_provenance": {
            "original_donor": str(donor),
            "original_sha256": actual_sha,
            "original_epoch": expected_epoch,
            "selected_state": "ema",
            "fresh_init": True,
            "run_state_copied": False,
        },
    }
    if legacy_combined:
        compact["selected_ema_provenance"]["legacy_architecture_resolution"] = {
            "architecture": "combined", "original_field_missing": True,
            "basis": "explicit pinned-SHA version3 compatibility; strict model state validation still required",
        }
    with derived.open("xb") as stream:
        torch.save(compact, stream)
    return {"path": str(derived), "sha256": sha256(derived)}


def validate_gate(
    report: dict,
    *,
    arm: str,
    manifest_sha: str,
    donor_sha: str,
    derived_sha: str,
) -> None:
    expected = {
        "status": "completed",
        "manifest_sha256": manifest_sha,
        "arm": arm,
        "donor_sha256": donor_sha,
        "derived_init_sha256": derived_sha,
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"resource gate identity mismatch: {key}")
    if "V100" not in report.get("gpu", ""):
        raise ValueError("resource gate must run on a real V100")
    for key, maximum in (("gflops", 100.0), ("fp16_ms", 50.0)):
        value = report.get(key, float("nan"))
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError(f"resource gate failed: {arm} {key}={value}")
    required = (
        "finite_step",
        "model_zero_step_selected_ema_equal",
        "ema_zero_step_selected_ema_equal",
        "model_ema_outputs_equal",
        "paired_inputs_equal",
        "input_finite",
        "fresh_optimizer_scaler_scheduler",
        "preflight_model_discarded_before_training",
    )
    if not all(report.get(key) is True for key in required):
        raise ValueError("resource gate did not complete correctness and EMA parity checks")
    for key in ("postprocess_ms", "postprocess_p95_ms"):
        value = report.get(key, float("nan"))
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"missing/invalid separate postprocessing timing: {key}")


def verify_manifest(root: Path) -> None:
    manifest = root / "code_manifest.sha256"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split(maxsplit=1)
        relative = relative.lstrip(" *")
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"code manifest mismatch: {relative}")


def reserve_output(out: Path, log_dir: Path, provenance: dict) -> None:
    refuse_existing_targets((out, log_dir))
    out.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    (out / "launch_provenance.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=RUN_NAMES)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    command = [sys.executable, "-u", "-m", "aic.train", *experiment_arguments(args.arm)]
    if args.print_command:
        print(json.dumps(command, ensure_ascii=False))
        return

    donor = DONORS[args.arm]
    donor_path = Path(donor["path"])
    derived_path = Path(init_path(args.arm))
    report_path = Path(gate_path(args.arm))
    out = Path(f"{WORKSPACE}/runs/{RUN_NAMES[args.arm]}")
    log_dir = Path(f"{WORKSPACE}/logs/{RUN_NAMES[args.arm]}")
    refuse_existing_targets((out, log_dir, derived_path, report_path))
    verify_manifest(root)
    manifest_sha = sha256(root / "code_manifest.sha256")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-u", "continuation_preflight.py", args.arm,
         "--output", str(report_path), "--derived-init", str(derived_path)],
        cwd=root,
        check=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    derived_sha = sha256(derived_path)
    validate_gate(
        report,
        arm=args.arm,
        manifest_sha=manifest_sha,
        donor_sha=donor["sha256"],
        derived_sha=derived_sha,
    )
    validate_input_provenance(report, Path(WORKSPACE))
    if sha256(donor_path) != donor["sha256"]:
        raise ValueError("original donor changed after preflight")
    reserve_output(out, log_dir, {
        "arm": args.arm,
        "run_name": RUN_NAMES[args.arm],
        "manifest_sha256": manifest_sha,
        "original_donor": donor,
        "derived_init": {"path": str(derived_path), "sha256": derived_sha},
        "selected_state": "ema",
        "fresh_optimizer_scaler_scheduler": True,
        "resource_gate": report,
        "data_provenance": {key: report[key] for key in (
            "index_sha256", "native_manifest_sha256", "native_health_sha256"
        )},
        "validation_protocol": {"official": 6953, "additional_source_negatives": 2498},
        "reference_baseline": REFERENCE_BASELINES[args.arm],
        "random_seeds": {"split_global_augmentation": 42, "train_sampler": 43},
        "command": command,
    })
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
