"""Immutable, resource-gated launch recipes for the approved native experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

WORKSPACE = Path("/scratch/ws/aaturevich-aic")
RUN_NAMES = {"forensic576": "v5_f576_native_p1", "forensic1024": "v5_f1024_native_p1",
             "wavelet": "v5_wavelet_full_native_p1"}
COMBINED_DONOR = WORKSPACE / "slop-detection/checkpoints/maxvit576-combined/base/best.pth"
WAVELET_DONOR = WORKSPACE / "runs/v5_wavelet_detail_half_native/best.pth"
DONOR_SHA = dict.fromkeys(("forensic576", "forensic1024"),
    "c19572efc63bb3e24c1be5c105b35251624bff823845c30b5c991d27dbe55b66")
DONOR_SHA["wavelet"] = "0065787594f2315c2b4bf4236e78d31909396e5a8b8e10aff763f3d65e8ef666"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def donor_path(arm: str) -> Path:
    return WAVELET_DONOR if arm == "wavelet" else COMBINED_DONOR


def experiment_arguments(arm: str) -> list[str]:
    if arm not in RUN_NAMES:
        raise ValueError(f"unknown arm: {arm}")
    wavelet = arm == "wavelet"
    name = RUN_NAMES[arm]
    arguments = [
        "--data", str(WORKSPACE / "data_native"),
        "--mask-data", str(WORKSPACE / "data"),
        "--index", str(WORKSPACE / "work/meta/train_full.csv"),
        "--no-auto-data", "--out", str(WORKSPACE / "runs" / name),
        "--log-dir", str(WORKSPACE / "logs" / name), "--run-name", name,
        "--architecture", "wavelet" if wavelet else "combined",
        "--encoder", "tu-maxvit_tiny_tf_512.in1k", "--encoder-weights", "none",
        "--decoder-channels", "128", "64", "32", "16", "8", "--no-decoder-attention",
        "--size", "1024" if wavelet else "576", "--epochs", "2" if wavelet else "1",
        "--epoch-samples", "50000" if wavelet else "25000", "--batch-size", "12",
        "--lr", "1.5e-5", "--encoder-lr-scale", "1", "--detail-lr-scale", "10",
        "--weight-decay", "0.01", "--lr-schedule", "constant", "--warmup-ratio", "0",
        "--num-workers", "8", "--seed", "42", "--neg-fraction", "0.1", "--val-ratio", "0.06",
        "--bce-weight", "1", "--dice-weight", "1", "--cls-weight", "0.5",
        "--lovasz-weight", "0.5", "--aux-weight", "0.25", "--edge-weight", "0.2",
        "--negative-area-weight", "0.1", "--negative-area-target", "0.005",
        "--boundary-radius", "2", "--positive-only-mask-loss", "--soft-mask",
        "--aug-preset", "mild_freq", "--channels-last", "--ema-decay", "0.999",
        "--init-from", str(donor_path(arm)), "--eval-before-train",
        "--no-comet", "--comet-samples-per-class", "0",
    ]
    if not wavelet:
        arguments += ["--augmentation-size", "1024", "--forensic-size",
                      "1024" if arm == "forensic1024" else "576"]
    return arguments


def validate_gate(report: dict, arm: str, manifest_sha: str) -> None:
    if report.get("manifest_sha256") != manifest_sha:
        raise ValueError("resource gate belongs to different code")
    result = report.get("arms", {}).get(arm, {})
    if result.get("donor_sha256") != DONOR_SHA[arm]:
        raise ValueError("resource gate belongs to different donor")
    for key, maximum in (("gflops", 100.0), ("fp16_ms", 50.0)):
        value = result.get(key, float("nan"))
        if not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError(f"resource gate failed: {arm} {key}={value}")
    if not all(result.get(key) is True for key in ("passed", "finite_step", "paired_inputs_equal")):
        raise ValueError("resource gate did not complete all correctness checks")


def validate_input_provenance(report: dict, workspace: Path = WORKSPACE) -> None:
    paths = {"index_sha256": "work/meta/train_full.csv",
             "native_manifest_sha256": "data_native.manifest.json",
             "native_health_sha256": "data_native.health.json"}
    for key, relative in paths.items():
        path = workspace / relative
        if not path.is_file() or sha256(path) != report.get(key):
            raise ValueError(f"data provenance changed since preflight: {relative}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=RUN_NAMES)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    command = [sys.executable, "-u", "-m", "aic.train", *experiment_arguments(args.arm)]
    if args.print_command:
        print(json.dumps(command, ensure_ascii=False))
        return
    root = Path(__file__).resolve().parent
    subprocess.run(["sha256sum", "--check", "--quiet", "code_manifest.sha256"], cwd=root, check=True)
    manifest_sha = sha256(root / "code_manifest.sha256")
    gate = json.loads((root / "resource_gates.json").read_text())
    validate_gate(gate, args.arm, manifest_sha)
    validate_input_provenance(gate)
    if sha256(donor_path(args.arm)) != DONOR_SHA[args.arm]:
        raise ValueError("donor checkpoint changed")
    out = WORKSPACE / "runs" / RUN_NAMES[args.arm]
    if out.exists():
        raise FileExistsError(f"refusing to overwrite run: {out}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "launch_provenance.json").write_text(json.dumps({
        "arm": args.arm, "manifest_sha256": manifest_sha,
        "donor_sha256": DONOR_SHA[args.arm], "command": command,
        "resource_gate": gate["arms"][args.arm],
        "data_provenance": {key: gate[key] for key in ("index_sha256",
            "native_manifest_sha256", "native_health_sha256")}}, indent=2))
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
