"""Strict per-route FLOPs and optional latency gate for MoE v6."""

from __future__ import annotations

import argparse
import json
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from .moe import (
    DEPLOYMENT_CEILING_GFLOPS,
    EXPERT_SIZE,
    ROUTE_CLEAN,
    ROUTE_OBVIOUS,
    ROUTE_SUBTLE,
    HardRoutedMoE,
    ImageRouter,
    build_expert,
)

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
    subtle = build_expert(encoder_weights=None, deep_supervision=True).eval().to(device)
    obvious = build_expert(encoder_weights=None, deep_supervision=True).eval().to(device)
    # Non-0.5 values force the deployed per-expert logit calibration path to be
    # included in the trace as well.
    model = HardRoutedMoE(
        router, subtle, obvious,
        subtle_mask_threshold=0.49, obvious_mask_threshold=0.49,
    ).eval().to(device)
    image = torch.randn(1, 3, EXPERT_SIZE, EXPERT_SIZE, device=device)
    forensic = torch.randn_like(image)

    router_gflops = _strict_gflops(router, image)
    subtle_gflops = _strict_gflops(subtle, image, forensic_image=forensic)
    obvious_gflops = _strict_gflops(obvious, image, forensic_image=forensic)
    clean_route = _strict_gflops(
        model, image, forensic_image=forensic, forced_route=ROUTE_CLEAN
    )
    subtle_route = _strict_gflops(
        model, image, forensic_image=forensic, forced_route=ROUTE_SUBTLE
    )
    obvious_route = _strict_gflops(
        model, image, forensic_image=forensic, forced_route=ROUTE_OBVIOUS
    )
    errors = []
    if not MIN_ROUTER_GFLOPS <= router_gflops <= MAX_ROUTER_GFLOPS:
        errors.append(f"router {router_gflops:.3f} is outside [{MIN_ROUTER_GFLOPS}, {MAX_ROUTER_GFLOPS}]")
    for name, value in (("subtle", subtle_gflops), ("obvious", obvious_gflops)):
        if not MIN_EXPERT_GFLOPS <= value <= MAX_EXPERT_GFLOPS:
            errors.append(f"{name} expert {value:.3f} is outside [{MIN_EXPERT_GFLOPS}, {MAX_EXPERT_GFLOPS}]")
    for name, value in (("subtle", subtle_route), ("obvious", obvious_route)):
        if value > DEPLOYMENT_CEILING_GFLOPS:
            errors.append(
                f"{name} route {value:.3f} exceeds internal ceiling "
                f"{DEPLOYMENT_CEILING_GFLOPS:.1f}"
            )

    result: dict[str, object] = {
        "strict_gflops": {
            "router": router_gflops,
            "subtle_expert": subtle_gflops,
            "obvious_expert": obvious_gflops,
            "clean_route": clean_route,
            "subtle_route": subtle_route,
            "obvious_route": obvious_route,
        },
        "deployment_ceiling_gflops": DEPLOYMENT_CEILING_GFLOPS,
        "competition_limit_gflops": 100.0,
        "minimum_margin_gflops": 100.0 - max(subtle_route, obvious_route),
        "errors": errors,
        "passed": not errors,
    }
    if latency:
        if not device.startswith("cuda"):
            raise ValueError("latency measurement requires CUDA")
        model = model.half()
        image, forensic = image.half(), forensic.half()
        result["latency_ms"] = {
            "clean_route": _latency_ms(model, image, forensic, ROUTE_CLEAN, latency_iters),
            "subtle_route": _latency_ms(model, image, forensic, ROUTE_SUBTLE, latency_iters),
            "obvious_route": _latency_ms(model, image, forensic, ROUTE_OBVIOUS, latency_iters),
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
