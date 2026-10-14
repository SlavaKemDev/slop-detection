"""Clean YAML launcher for the independent MoE v6 components."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml


def _arguments(values: dict) -> list[str]:
    result: list[str] = []
    for key, value in values.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        result.append(flag)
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
        "--stage",
        choices=["budget", "router", "subtle", "obvious", "calibrate", "holdout", "all"],
        default="all",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def commands(config: dict) -> dict[str, list[str]]:
    data = config["data"]
    paths = config["paths"]
    run_root = Path(paths["run_root"])
    common_data = {
        "data": data["image_root"],
        "index": data["index"],
    }
    router = {
        **common_data,
        "mask_data": data["mask_root"],
        "out": str(run_root / "router"),
        "augmentation_size": data["augmentation_size"],
        "val_ratio": data["val_ratio"],
        "holdout_ratio": data["holdout_ratio"],
        "stage1_neg_val_ratio": data["stage1_neg_val_ratio"],
        "stage1_neg_holdout_ratio": data["stage1_neg_holdout_ratio"],
        **config["router"],
    }
    expert_common = {
        **common_data,
        "mask_data": data["mask_root"],
        "no_auto_data": True,
        "augmentation_size": data["augmentation_size"],
        "val_ratio": data["val_ratio"],
        "holdout_ratio": data["holdout_ratio"],
        "stage1_neg_val_ratio": data["stage1_neg_val_ratio"],
        "stage1_neg_holdout_ratio": data["stage1_neg_holdout_ratio"],
        **config["experts"]["common"],
    }

    result = {
        "budget": [sys.executable, "-m", "aic.moe_flops", "--json"],
        "router": [sys.executable, "-m", "aic.train_router", *_arguments(router)],
    }
    for role in ("subtle", "obvious"):
        values = {
            **expert_common,
            **config["experts"][role],
            "out": str(run_root / role),
            "run_name": f"{config['run_name']}-{role}",
        }
        result[role] = [sys.executable, "-m", "aic.train", *_arguments(values)]
    frozen_components = {
        **common_data,
        "mask_data": data["mask_root"],
        "router_checkpoint": str(run_root / "router" / "best.pth"),
        "subtle_checkpoint": str(run_root / "subtle" / "best.pth"),
        "obvious_checkpoint": str(run_root / "obvious" / "best.pth"),
        "val_ratio": data["val_ratio"],
        "holdout_ratio": data["holdout_ratio"],
        "stage1_neg_val_ratio": data["stage1_neg_val_ratio"],
        "stage1_neg_holdout_ratio": data["stage1_neg_holdout_ratio"],
        "batch_size": config["deployment"]["batch_size"],
        "num_workers": config["deployment"]["num_workers"],
        "channels_last": config["deployment"]["channels_last"],
        "use_ema": config["deployment"]["use_ema"],
    }
    calibration_out = Path(paths["calibration_out"])
    result["calibrate"] = [
        sys.executable, "-m", "aic.calibrate_moe",
        *_arguments({**frozen_components, "out": str(calibration_out)}),
    ]
    result["holdout"] = [
        sys.executable, "-m", "aic.eval_moe",
        *_arguments({
            **frozen_components,
            "deployment_config": str(calibration_out / "deployment.json"),
            "out": paths["holdout_out"],
        }),
    ]
    return result


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    selected = ("budget", "router", "subtle", "obvious", "calibrate", "holdout") \
        if args.stage == "all" else (args.stage,)
    available = commands(config)
    for stage in selected:
        command = available[stage]
        print(f"[{stage}] {shlex.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
