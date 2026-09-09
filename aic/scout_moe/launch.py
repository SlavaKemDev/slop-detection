"""YAML launcher for the separated scout and specialist pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


STAGES = ("budget", "extract", "scout", "routes", "generalist", "small")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/slava_moe_v7/pipeline_hse.yaml")
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_stage(config: dict, stage: str):
    if stage == "budget":
        from .budget import run
        return run(config)
    if stage == "extract":
        from .checkpoint import run
        return run(config)
    if stage == "scout":
        from .train_scout import run
        return run(config)
    if stage == "routes":
        from .routes import run
        return run(config)
    if stage in {"generalist", "small"}:
        from .train_expert import run
        return run(config, stage)
    raise ValueError(stage)


def main() -> None:
    args = parse_args()
    path = Path(args.config).expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if int(config.get("architecture_version", -1)) != 7:
        raise ValueError("expected architecture_version: 7")
    stages = STAGES if args.stage == "all" else (args.stage,)
    if args.dry_run:
        print(json.dumps({
            "config": str(path),
            "run_root": config["paths"]["run_root"],
            "stages": stages,
            "outputs": {
                "scout": str(Path(config["paths"]["run_root"]) / "scout"),
                "initial_expert": str(Path(config["paths"]["run_root"]) / "init"),
                "manifests": str(Path(config["paths"]["run_root"]) / "manifests"),
                "generalist": str(Path(config["paths"]["run_root"]) / "experts/generalist"),
                "small": str(Path(config["paths"]["run_root"]) / "experts/small"),
            },
        }, indent=2, ensure_ascii=False))
        return
    for stage in stages:
        print(f"=== v7 stage: {stage} ===", flush=True)
        run_stage(config, stage)


if __name__ == "__main__":
    main()
