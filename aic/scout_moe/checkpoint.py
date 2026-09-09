"""Extract one standalone expert from a v6 MoE checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch

from aic.moe import build_expert
from . import ARCHITECTURE_VERSION


def _unwrap_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for prefix in ("module.", "_orig_mod."):
        if state and all(key.startswith(prefix) for key in state):
            return {key.removeprefix(prefix): value for key, value in state.items()}
    return state


def extract_expert_state(
    checkpoint: dict, expert_index: int, use_ema: bool
) -> dict[str, torch.Tensor]:
    state = checkpoint.get("ema") if use_ema else checkpoint.get("model")
    if state is None:
        requested = "EMA" if use_ema else "model"
        raise ValueError(f"source checkpoint has no {requested} state")
    state = _unwrap_prefix(state)
    prefix = f"experts.{expert_index}."
    expert = {key.removeprefix(prefix): value for key, value in state.items()
              if key.startswith(prefix)}
    if not expert:
        raise ValueError(f"source checkpoint contains no {prefix} tensors")
    return expert


def run(config: dict) -> Path:
    paths, source = config["paths"], config["source_expert"]
    source_path = Path(source["checkpoint"]).expanduser().resolve()
    output_path = Path(paths["run_root"]).expanduser().resolve() / "init" / "expert.pth"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False, mmap=True)
    expert_index = int(source.get("index", 0))
    state = extract_expert_state(checkpoint, expert_index, bool(source.get("use_ema", False)))
    # A strict load catches architecture drift before a cluster job starts training.
    model = build_expert(encoder_weights=None, deep_supervision=True)
    model.load_state_dict(state, strict=True)
    torch.save({
        "architecture_version": ARCHITECTURE_VERSION,
        "component": "expert_initialization",
        "model": state,
        "source_checkpoint": str(source_path),
        "source_expert_index": expert_index,
        "source_use_ema": bool(source.get("use_ema", False)),
    }, output_path)
    print(f"extracted expert {expert_index}: {output_path}", flush=True)
    return output_path
