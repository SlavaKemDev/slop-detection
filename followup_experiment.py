"""Fail-closed launcher for the approved three-arm native Wavelet matrix."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

from native_experiment import WORKSPACE, experiment_arguments as pilot_arguments
from native_experiment import sha256, validate_input_provenance

RUN_NAMES = {"control": "v5_wavelet_native_control_4x50k",
             "small": "v5_wavelet_native_small_4x50k",
             "skip": "v5_wavelet_native_skip_4x50k"}


def validate_matrix(matrix: dict) -> None:
    if matrix.get("schema_version") != 1:
        raise ValueError("unsupported followup matrix schema")
    donor = PurePosixPath(matrix.get("donor_path", ""))
    if not donor.is_relative_to("/scratch/ws/aaturevich-aic/runs") or ".." in donor.parts:
        raise ValueError("donor must be an explicit checkpoint under workspace runs")
    if donor.name != "best.pth":
        raise ValueError("matrix requires an immutable selected best.pth donor")
    if not re.fullmatch(r"[0-9a-f]{64}", matrix.get("donor_sha256", "")):
        raise ValueError("matrix requires exact donor SHA256")
    score = matrix.get("donor_initial_aic")
    if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("matrix requires finite same-native donor baseline")


def experiment_arguments(arm: str, matrix: dict) -> list[str]:
    validate_matrix(matrix)
    if arm not in RUN_NAMES:
        raise ValueError(f"unknown followup arm: {arm}")
    arguments = pilot_arguments("wavelet")
    replacements = {"--epochs": "4", "--init-from": matrix["donor_path"],
                    "--out": str(WORKSPACE / "runs" / RUN_NAMES[arm]),
                    "--log-dir": str(WORKSPACE / "logs" / RUN_NAMES[arm]),
                    "--run-name": RUN_NAMES[arm]}
    for flag, value in replacements.items():
        arguments[arguments.index(flag) + 1] = value
    arguments += ["--small-boost", "0.5" if arm == "small" else "0"]
    if arm == "skip":
        arguments.append("--wavelet-detail-skip")
    return arguments


def validate_gate(report: dict, arm: str, manifest_sha: str, matrix: dict) -> None:
    validate_matrix(matrix)
    if arm not in RUN_NAMES:
        raise ValueError(f"unknown followup arm: {arm}")
    if report.get("manifest_sha256") != manifest_sha:
        raise ValueError("resource gate belongs to different code/matrix")
    if "V100" not in report.get("gpu", ""):
        raise ValueError("resource gate must run on a real V100")
    result = report.get("arms", {}).get("skip" if arm == "skip" else "control", {})
    if result.get("donor_sha256") != matrix["donor_sha256"]:
        raise ValueError("resource gate belongs to different donor")
    for key, maximum in (("gflops", 100.), ("fp16_ms", 50.)):
        value = result.get(key, float("nan"))
        if not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError(f"resource gate failed: {arm} {key}={value}")
    for key in ("postprocess_ms", "postprocess_p95_ms"):
        value = result.get(key, float("nan"))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"missing/invalid separate postprocessing timing: {key}")
    required = ["passed", "finite_step", "model_zero_step_equal", "ema_zero_step_equal", "rng_equal"]
    if arm == "skip":
        required.append("skip_updated")
    if not all(result.get(key) is True for key in required):
        raise ValueError("resource gate did not complete correctness/parity/update checks")


def reserve_output(out: Path, provenance: dict, *, log_dir: Path | None = None) -> None:
    # Check both before creating either; mkdir(exist_ok=False) also rejects races.
    for target in (out, log_dir):
        if target is not None and target.exists():
            raise FileExistsError(f"refusing to reuse output: {target}")
    out.mkdir(parents=True, exist_ok=False)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=False)
    (out / "launch_provenance.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=RUN_NAMES)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    matrix = json.loads((root / "matrix.json").read_text(encoding="utf-8"))
    command = [sys.executable, "-u", "-m", "aic.train", *experiment_arguments(args.arm, matrix)]
    if args.print_command:
        print(json.dumps(command, ensure_ascii=False))
        return
    subprocess.run(["sha256sum", "--check", "--quiet", "code_manifest.sha256"], cwd=root, check=True)
    manifest_sha = sha256(root / "code_manifest.sha256")
    report = json.loads((root / "followup_gates.json").read_text(encoding="utf-8"))
    validate_gate(report, args.arm, manifest_sha, matrix)
    validate_input_provenance(report)
    if sha256(Path(matrix["donor_path"])) != matrix["donor_sha256"]:
        raise ValueError("selected donor changed after preflight")
    reserve_output(WORKSPACE / "runs" / RUN_NAMES[args.arm], {
        "arm": args.arm, "matrix": matrix, "manifest_sha256": manifest_sha,
        "resource_gate": report["arms"]["skip" if args.arm == "skip" else "control"],
        "data_provenance": {key: report[key] for key in ("index_sha256",
            "native_manifest_sha256", "native_health_sha256")}, "command": command},
        log_dir=WORKSPACE / "logs" / RUN_NAMES[args.arm])
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
