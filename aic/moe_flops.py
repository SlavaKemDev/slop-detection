"""Strict per-route FLOPs and optional latency gate for the top-1 MoE."""

from __future__ import annotations

import argparse
import json
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from .moe import (COMPETITION_LIMIT_GFLOPS, DEPLOYMENT_CEILING_GFLOPS,
                  EXPERT_NAMES, EXPERT_SIZE, ImageRouter, SoftToHardMoE,
                  build_expert)

MIN_ROUTER_GFLOPS = 4.9
MAX_ROUTER_GFLOPS = 10.0
MIN_EXPERT_GFLOPS = 90.0
MAX_EXPERT_GFLOPS = 95.0


def _strict_gflops(function, *inputs, **kwargs) -> float:
    with FlopCounterMode(display=False) as counter:
        with torch.no_grad():
            function(*inputs, **kwargs)
    return counter.get_total_flops() / 1e9


@torch.no_grad()
def _latency_ms(model, image, forensic, route: int, iterations: int) -> float:
    for _ in range(10):
        model(image, forensic_image=forensic, forced_route=route)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        model(image, forensic_image=forensic, forced_route=route)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000 / iterations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--latency", action="store_true")
    parser.add_argument("--latency-iters", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def measure(device: str = "cpu", latency: bool = False,
            latency_iters: int = 30) -> dict[str, object]:
    router = ImageRouter().eval().to(device)
    experts = [
        build_expert(encoder_weights=None, deep_supervision=True).eval().to(device)
        for _ in EXPERT_NAMES
    ]
    model = SoftToHardMoE(router, experts).eval().to(device)
    image = torch.randn(1, 3, EXPERT_SIZE, EXPERT_SIZE, device=device)
    forensic = torch.randn_like(image)

    router_gflops = _strict_gflops(router, image)
    expert_gflops = [
        _strict_gflops(expert, image, forensic_image=forensic)
        for expert in experts
    ]
    route_gflops = [
        _strict_gflops(model, image, forensic_image=forensic, forced_route=index)
        for index in range(len(experts))
    ]
    errors = []
    if not MIN_ROUTER_GFLOPS <= router_gflops <= MAX_ROUTER_GFLOPS:
        errors.append(
            f"router {router_gflops:.3f} is outside "
            f"[{MIN_ROUTER_GFLOPS}, {MAX_ROUTER_GFLOPS}]"
        )
    for name, expert_value, route_value in zip(
            EXPERT_NAMES, expert_gflops, route_gflops):
        if not MIN_EXPERT_GFLOPS <= expert_value <= MAX_EXPERT_GFLOPS:
            errors.append(
                f"{name} {expert_value:.3f} is outside "
                f"[{MIN_EXPERT_GFLOPS}, {MAX_EXPERT_GFLOPS}]"
            )
        if route_value > DEPLOYMENT_CEILING_GFLOPS:
            errors.append(
                f"{name} route {route_value:.3f} exceeds internal ceiling "
                f"{DEPLOYMENT_CEILING_GFLOPS:.1f}"
            )

    strict = {"router": router_gflops}
    strict.update({name: value for name, value in zip(EXPERT_NAMES, expert_gflops)})
    strict.update({f"route_{name}": value for name, value in zip(EXPERT_NAMES, route_gflops)})
    result: dict[str, object] = {
        "strict_gflops": strict,
        "dense_training_forward_gflops": router_gflops + sum(expert_gflops),
        "experts_executed_per_deployed_image": 1,
        "deployment_ceiling_gflops": DEPLOYMENT_CEILING_GFLOPS,
        "competition_limit_gflops": COMPETITION_LIMIT_GFLOPS,
        "minimum_margin_gflops": COMPETITION_LIMIT_GFLOPS - max(route_gflops),
        "errors": errors,
        "passed": not errors,
    }
    if latency:
        if not device.startswith("cuda"):
            raise ValueError("latency measurement requires CUDA")
        model = model.half()
        image, forensic = image.half(), forensic.half()
        result["latency_ms"] = {
            name: _latency_ms(model, image, forensic, index, latency_iters)
            for index, name in enumerate(EXPERT_NAMES)
        }
    return result


def main() -> None:
    args = parse_args()
    result = measure(args.device, args.latency, args.latency_iters)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
