"""YAML-only launcher for the joint soft-to-hard MoE v6 pipeline."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml


BOOLEAN_OPTIONAL_ARGUMENTS = {
    "channels_last",
    "comet",
    "positive_only_mask_loss",
    "soft_mask",
    "use_ema",
}


def _arguments(values: dict) -> list[str]:
    result: list[str] = []
    for key, value in values.items():
        if value is None:
            continue
        if value is False:
            if key in BOOLEAN_OPTIONAL_ARGUMENTS:
                result.append("--no-" + key.replace("_", "-"))
            continue
        result.append("--" + key.replace("_", "-"))
        if value is True:
            continue
        if isinstance(value, (list, tuple)):
            result.extend(str(item) for item in value)
        else:
            result.append(str(value))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/moe_v6.yaml")
    parser.add_argument(
        "--stage", choices=["budget", "train", "calibrate", "holdout", "all"],
        default="all",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def commands(config: dict) -> dict[str, list[str]]:
    data, paths = config["data"], config["paths"]
    run_root = Path(paths["run_root"])
    data_runtime = {
        "project_root": paths.get("project_root", "."),
        "data_root": paths.get("data_root", "data"),
        "data": data.get("image_root"),
        "mask_data": data.get("mask_root"),
        "index": data.get("index"),
        "no_auto_data": data.get("no_auto_data", False),
        "download_workers": data.get("download_workers", 12),
        "extract_workers": data.get("extract_workers", 8),
        "prepare_workers": data.get("prepare_workers", 8),
        "keep_archives": data.get("keep_archives", False),
    }
    split = {
        "augmentation_size": data["augmentation_size"],
        "val_ratio": data["val_ratio"],
        "holdout_ratio": data["holdout_ratio"],
        "stage1_neg_val_ratio": data["stage1_neg_val_ratio"],
        "stage1_neg_holdout_ratio": data["stage1_neg_holdout_ratio"],
        "holdout_generators": data.get("holdout_generators"),
        "no_src_negatives": data.get("no_src_negatives", False),
        "src_negative_limit": data.get("src_negative_limit"),
    }
    train = {
        **data_runtime,
        **split,
        "out": str(run_root),
        "log_dir": paths.get("log_dir"),
        "run_name": config["run_name"],
        **config["model"],
        **config["training"],
        **config["loss"],
        **config["routing"],
        **config.get("comet", {}),
        **config.get("publishing", {}),
    }
    frozen = {
        **data_runtime,
        **{key: value for key, value in split.items() if key != "augmentation_size"},
        "checkpoint": str(run_root / "best.pth"),
        "batch_size": config["deployment"]["batch_size"],
        "num_workers": config["deployment"]["num_workers"],
        "channels_last": config["deployment"]["channels_last"],
        "use_ema": config["deployment"]["use_ema"],
    }
    calibration_out = Path(paths["calibration_out"])
    return {
        "budget": [sys.executable, "-m", "aic.moe_flops", "--json"],
        "train": [sys.executable, "-m", "aic.train_moe", *_arguments(train)],
        "calibrate": [
            sys.executable, "-m", "aic.calibrate_moe",
            *_arguments({**frozen, "out": str(calibration_out)}),
        ],
        "holdout": [
            sys.executable, "-m", "aic.eval_moe",
            *_arguments({
                **frozen,
                "deployment_config": str(calibration_out / "deployment.json"),
                "out": paths["holdout_out"],
            }),
        ],
    }


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    selected = ("budget", "train", "calibrate", "holdout") \
        if args.stage == "all" else (args.stage,)
    available = commands(config)
    for stage in selected:
        command = available[stage]
        print(f"[{stage}] {shlex.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
