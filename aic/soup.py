"""Greedy/uniform model soup без увеличения стоимости инференса."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import DatasetConfig, ManipulationDataset, encoder_preprocessing
from .engine import collect_val_stats, tune_thresholds
from .index import build_index, split_index
from .model import build_model
from .sources import make_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--mask-data", default=None)
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--uniform", action="store_true",
                        help="усреднить все веса; по умолчанию greedy по validation AIC")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def _model_from_args(saved: dict) -> torch.nn.Module:
    return build_model(
        encoder=saved["encoder"], decoder=saved["decoder"], encoder_weights=None,
        use_forensic_stem=not saved["no_forensic_stem"],
        decoder_attention=None if saved.get("no_decoder_attention", False) else "scse",
        deep_supervision=not saved.get("no_deep_supervision", False),
    )


def _state(checkpoint: dict) -> dict[str, torch.Tensor]:
    return checkpoint["ema"] if checkpoint.get("ema") else checkpoint["model"]


def _average(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    result = copy.deepcopy(states[0])
    for key, value in result.items():
        if value.dtype.is_floating_point:
            total = value.to(torch.float64)
            for state in states[1:]:
                total.add_(state[key].to(torch.float64))
            result[key] = (total / len(states)).to(value.dtype)
        else:
            # Счётчики BatchNorm не являются параметрами модели.
            result[key] = value.clone()
    return result


def main() -> None:
    args = parse_args()
    checkpoints = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in args.checkpoints
    ]
    if any(checkpoint.get("architecture_version") != 2 for checkpoint in checkpoints):
        raise ValueError("model soup поддерживает только checkpoint architecture_version=2")
    saved = checkpoints[0]["args"]
    signature = {
        key: saved.get(key)
        for key in ("encoder", "decoder", "size", "no_forensic_stem",
                    "no_decoder_attention", "no_deep_supervision")
    }
    for path, checkpoint in zip(args.checkpoints[1:], checkpoints[1:]):
        other = {key: checkpoint["args"].get(key) for key in signature}
        if other != signature:
            raise ValueError(f"несовместимая архитектура в {path}: {other} != {signature}")

    index = build_index(
        args.index,
        use_src_negatives=not saved.get("no_src_negatives", False),
        src_negative_limit=saved.get("src_negative_limit"),
        seed=saved.get("seed", 42),
    )
    train_idx, val_idx = split_index(
        index, saved.get("val_ratio", 0.06), saved.get("seed", 42)
    )
    del train_idx
    print(f"validation для soup: {len(val_idx)} изображений", flush=True)
    preprocessing = encoder_preprocessing(saved["encoder"])
    image_source = make_source(args.data)
    mask_source = make_source(args.mask_data) if args.mask_data else image_source
    dataset = ManipulationDataset(
        val_idx, image_source, mask_source,
        DatasetConfig(
            size=saved["size"], train=False, seed=saved.get("seed", 42),
            interpolation=preprocessing["interpolation"],
        ),
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = (torch.bfloat16 if device == "cuda" and
                 torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)
    model = _model_from_args(saved).to(device).eval()
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 3)

    def evaluate(state: dict[str, torch.Tensor]) -> dict:
        model.load_state_dict(state)
        stats = collect_val_stats(
            model, loader, device, thresholds, amp_dtype,
            kind=val_idx["kind"].to_numpy(),
            channels_last=saved.get("channels_last", False),
        )
        return tune_thresholds(stats)

    order = sorted(
        range(len(checkpoints)),
        key=lambda i: checkpoints[i].get("best", {}).get("aic", -1.0),
        reverse=True,
    )
    states = [_state(checkpoint) for checkpoint in checkpoints]
    if args.uniform:
        selected = order
        soup_state = _average([states[i] for i in selected])
        best = evaluate(soup_state)
    else:
        selected = [order[0]]
        soup_state = states[order[0]]
        best = evaluate(soup_state)
        print(f"старт {args.checkpoints[order[0]]}: AIC={best['aic']:.4f}", flush=True)
        for candidate in order[1:]:
            trial_indices = selected + [candidate]
            trial_state = _average([states[i] for i in trial_indices])
            trial = evaluate(trial_state)
            accepted = trial["aic"] > best["aic"]
            print(f"{'+' if accepted else '-'} {args.checkpoints[candidate]}: "
                  f"AIC={trial['aic']:.4f}", flush=True)
            if accepted:
                selected, soup_state, best = trial_indices, trial_state, trial

    output = copy.deepcopy(checkpoints[selected[0]])
    output.update({
        "model": soup_state,
        "ema": soup_state,
        "optimizer": None,
        "scheduler": None,
        "scaler": None,
        "best": best,
        "soup_sources": [args.checkpoints[i] for i in selected],
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, out)
    print(f"soup: {out}; моделей={len(selected)} AIC={best['aic']:.4f}", flush=True)


if __name__ == "__main__":
    main()
