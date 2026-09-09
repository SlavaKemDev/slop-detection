"""Strict worst-path FLOPs check for scout plus one heavy expert."""

from __future__ import annotations

import json

import torch
from torch.utils.flop_counter import FlopCounterMode

from aic.moe import COMPETITION_LIMIT_GFLOPS, EXPERT_SIZE, build_expert
from .model import build_scout
from .train_scout import _scout_model_config


def _flops(function, *inputs) -> float:
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        function(*inputs)
    return counter.get_total_flops() / 1e9


def run(config: dict) -> dict[str, float]:
    scout_config = _scout_model_config(config)
    scout_config["encoder_weights"] = None
    scout = build_scout(**scout_config).eval()
    expert = build_expert(encoder_weights=None, deep_supervision=False).eval()
    scout_size = int(config["scout"].get("size", 320))
    scout_image = torch.randn(1, 3, scout_size, scout_size)
    expert_image = torch.randn(1, 3, EXPERT_SIZE, EXPERT_SIZE)
    scout_gflops = _flops(scout, scout_image, scout_image)
    expert_gflops = _flops(expert, expert_image, expert_image)
    route_gflops = scout_gflops + expert_gflops
    result = {
        "scout_gflops": scout_gflops,
        "expert_gflops": expert_gflops,
        "route_gflops": route_gflops,
        "limit_gflops": COMPETITION_LIMIT_GFLOPS,
    }
    print(json.dumps(result, indent=2), flush=True)
    if route_gflops > COMPETITION_LIMIT_GFLOPS:
        raise RuntimeError(f"v7 route exceeds {COMPETITION_LIMIT_GFLOPS} strict GFLOPs")
    return result
