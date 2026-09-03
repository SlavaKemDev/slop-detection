"""Строгие FLOPs и latency кандидатов архитектур.

Лимит задачи — 100 строгих GFLOPs и 50 мс на изображение. Считаем именно
``torch.utils.flop_counter.FlopCounterMode``: в спорных случаях условие ссылается
на него, а fvcore/thop/ptflops возвращают MACs, то есть вдвое меньшее число.
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from .model import build_model

LIMIT_GFLOPS = 100.0
LIMIT_MS = 50.0

CANDIDATES = [
    ("tu-maxvit_tiny_tf_512.in1k", "unet"),
    ("resnet34", "unet"),
    ("resnet50", "unet"),
    ("timm-efficientnet-b3", "unet"),
    ("timm-efficientnet-b4", "unet"),
    ("timm-efficientnet-b5", "unet"),
    ("tu-convnext_tiny", "unet"),
    ("mit_b1", "unet"),
    ("mit_b2", "unet"),
    ("timm-efficientnet-b4", "fpn"),
    ("tu-convnext_tiny", "fpn"),
]


def strict_gflops(model: torch.nn.Module, size: int, device: str = "cpu") -> float:
    model = model.eval().to(device)
    x = torch.randn(1, 3, size, size, device=device)
    with FlopCounterMode(display=False) as counter:
        with torch.no_grad():
            model(x)
    return counter.get_total_flops() / 1e9


@torch.no_grad()
def latency_ms(model: torch.nn.Module, size: int, device: str, iters: int = 30) -> float:
    """Средняя latency при batch=1 в half precision — режим финального инференса."""
    if device == "cpu":
        return float("nan")
    model = model.eval().to(device).half()
    x = torch.randn(1, 3, size, size, device=device, dtype=torch.half)
    for _ in range(10):
        model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[576])
    ap.add_argument("--encoder", default="tu-maxvit_tiny_tf_512.in1k")
    ap.add_argument("--decoder", default="unet")
    ap.add_argument("--decoder-channels", type=int, nargs="+",
                    default=[128, 64, 32, 16, 8])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stem", action=argparse.BooleanOptionalAction, default=True,
                    help="считать с forensic-веткой")
    ap.add_argument("--decoder-attention", action="store_true")
    ap.add_argument("--forensic-activation", default="abs",
                    choices=["abs", "logabs", "square", "tlu"])
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--all-candidates", action="store_true")
    args = ap.parse_args()

    print(f"{'энкодер':>24} {'декодер':>12} {'размер':>7} {'GFLOPs':>9} {'запас':>7} {'мс':>7}")
    candidates = CANDIDATES if args.all_candidates else [(args.encoder, args.decoder)]
    for encoder, decoder in candidates:
        for size in args.sizes:
            model = None
            try:
                model = build_model(
                    encoder=encoder, decoder=decoder,
                    encoder_weights=None, use_forensic_stem=args.stem,
                    decoder_channels=tuple(args.decoder_channels),
                    decoder_attention="scse" if args.decoder_attention else None,
                    deep_supervision=False,
                    img_size=size if encoder.startswith("tu-") else None,
                    forensic_activation=args.forensic_activation,
                    classifier_mode="encoder",
                )
                g = strict_gflops(model, size)
                ms = latency_ms(model, size, args.device) if args.latency else float("nan")
                flag = "OK" if g <= LIMIT_GFLOPS else "ПРЕВ"
                print(f"{encoder:>24} {decoder:>12} {size:>7} {g:>9.1f} {flag:>7} {ms:>7.1f}")
            except Exception as exc:
                print(f"{encoder:>24} {decoder:>12} {size:>7}  ошибка: {type(exc).__name__}: {exc}")
            finally:
                if model is not None:
                    del model
                if args.device == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
