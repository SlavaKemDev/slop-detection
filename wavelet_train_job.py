"""Build and execute one arm of the controlled wavelet-detail/LL-only smoke."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Sequence


WORKSPACE = "/scratch/ws/aaturevich-aic"
NATIVE_SOURCE = (
    "multi:/scratch/ws/aaturevich-aic/native_stage/scratch,"
    "/home/aaturevich/aic_native_stage/home"
)
DONOR = (
    "/scratch/ws/aaturevich-aic/slop-detection/checkpoints/"
    "maxvit576-combined/base/best.pth"
)


def learning_rate_matches(actual: object, expected: float) -> bool:
    """Return whether an optimizer LR matches its contract up to float roundoff."""
    return isinstance(actual, (int, float)) and math.isclose(
        actual, expected, rel_tol=1e-12, abs_tol=0.0
    )


def build_train_args(variant: str) -> list[str]:
    if variant not in {"detail", "ll_only"}:
        raise ValueError(f"unknown wavelet variant: {variant}")
    output_name = f"v5_wavelet_{variant}_half_native"
    return [
        "-m", "aic.train",
        "--data", f"{WORKSPACE}/data_q98",
        "--train-data", NATIVE_SOURCE,
        "--val-data", NATIVE_SOURCE,
        "--mask-data", f"{WORKSPACE}/data",
        "--index", f"{WORKSPACE}/work/meta/train_full.csv",
        "--train-groups-file", f"{WORKSPACE}/work/native_ab_half/train_groups.txt",
        "--out", f"{WORKSPACE}/runs/{output_name}",
        "--log-dir", f"{WORKSPACE}/logs/{output_name}",
        "--run-name", output_name,
        "--architecture", "wavelet",
        "--wavelet-variant", variant,
        "--encoder", "tu-maxvit_tiny_tf_512.in1k",
        "--encoder-weights", "none",
        "--decoder-channels", "128", "64", "32", "16", "8",
        "--size", "1024",
        "--epochs", "1",
        "--batch-size", "12",
        "--lr", "1.5e-5",
        "--encoder-lr-scale", "1.0",
        "--detail-lr-scale", "10.0",
        "--weight-decay", "1e-2",
        "--lr-schedule", "constant",
        "--warmup-ratio", "0",
        "--num-workers", "8",
        "--seed", "42",
        "--neg-fraction", "0.10",
        "--val-ratio", "0.06",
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
        "--epoch-samples", "25000",
        "--ema-decay", "0.999",
        "--init-from", DONOR,
        "--no-comet",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["detail", "ll_only"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    train_args = build_train_args(args.variant)
    if args.dry_run:
        print(json.dumps([sys.executable, *train_args]))
        return 0
    os.execv(sys.executable, [sys.executable, *train_args])
    raise AssertionError("os.execv returned unexpectedly")


if __name__ == "__main__":
    raise SystemExit(main())
