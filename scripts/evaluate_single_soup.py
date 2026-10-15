"""Evaluate one fixed 50/50 soup of the two completed B4 warm controls on train-validation.

Run on the agreed server through run_comet.sh. No test access, training or downloads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import DatasetConfig, ManipulationDataset
from aic.engine import collect_val_stats, seed_worker, set_seed, tune_thresholds
from aic.model import build_model
from aic.sources import make_source
from scripts.evaluate_final_experts import final_validation
from scripts.log_final_submission import sha256


@torch.no_grad()
def average_state(left: dict, right: dict) -> dict:
    """Average every floating parameter/buffer; retain A's integer eval counters."""
    if not left or set(left) != set(right):
        raise ValueError("Soup state keys differ or are empty")
    result = {}
    for key, a in left.items():
        b = right[key]
        if (not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor)
                or a.is_meta or b.is_meta or a.layout != torch.strided or b.layout != torch.strided
                or a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                or a.is_complex() or a.is_quantized or b.is_quantized):
            raise ValueError(f"Incompatible soup tensor: {key}")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"Non-finite parent tensor: {key}")
        value = a * .5 + b * .5 if a.dtype.is_floating_point else a.clone()
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite averaged tensor: {key}")
        result[key] = value
    return result


def validate_parents(a: dict, b: dict, history_a: list, history_b: list) -> None:
    """Require full native warm runs from one baseline EMA and the same B4@768 recipe."""
    if not a.get("manifest_sha256") or a["manifest_sha256"] != b.get("manifest_sha256"):
        raise ValueError("Soup parents use different training manifests")
    for parent, history in ((a, history_a), (b, history_b)):
        saved = parent["args"]
        architecture = (saved.get("encoder"), saved.get("decoder"), saved.get("size"), saved.get("no_forensic_stem"),
                        saved.get("num_experts", 1), saved.get("encoder_normalization", False), saved.get("forensic_fusion", False),
                        tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))))
        if architecture != ("timm-efficientnet-b4", "unet", 768, False, 1, False, False, (256, 128, 64, 32, 16)):
            raise ValueError("Soup requires matching single-head B4@768/full-width UNet architecture")
        if (not saved.get("prepared_index") or not saved.get("native_val")
                or saved.get("limit_train") or saved.get("limit_val") or parent.get("posthoc")
                or any(key in parent.get("best", {}) for key in ("threshold_expert0", "threshold_expert1"))):
            raise ValueError("Soup requires untruncated native training parents without expert/posthoc policies")
        epochs = saved.get("epochs", 0)
        if (not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1
                or [row["epoch"] for row in history] != list(range(1, epochs + 1))):
            raise ValueError("Parent run is incomplete: adjacent history.json must reach its full epoch budget")
        if (not all(np.isfinite(row["aic"]) for row in history)
                or max(history, key=lambda row: row["aic"])["epoch"] != parent["epoch"]
                or parent["best"]["aic"] != history[parent["epoch"] - 1]["aic"]):
            raise ValueError("Parent checkpoint does not match the completed run's best validation epoch")
    keys = ("parent_checkpoint_sha256", "parent_epoch", "source_state")
    lineage = tuple((a.get("initialization") or {}).get(key) for key in keys)
    if (lineage != tuple((b.get("initialization") or {}).get(key) for key in keys)
            or not isinstance(lineage[0], str) or len(lineage[0]) != 64
            or any(c not in "0123456789abcdef" for c in lineage[0])
            or not isinstance(lineage[1], int) or isinstance(lineage[1], bool) or lineage[1] < 1 or lineage[2] != "ema"):
        raise ValueError("Soup parents must share the same baseline EMA SHA256 and epoch")
    for key, default in (("seed", 42), ("channels_last", False), ("preprocessed", False), ("mask_data", None)):
        if a["args"].get(key, default) != b["args"].get(key, default):
            raise ValueError(f"Parent preprocessing/configuration differs: {key}")
    if a.get("amp_dtype", "float16") != b.get("amp_dtype", "float16"):
        raise ValueError("Parent precision differs")


def export_soup(parent: dict, state: dict, best: dict, metadata: dict) -> dict:
    return dict(epoch=parent["epoch"], model=state, ema=None, args=dict(parent["args"]), best=best,
                manifest_sha256=parent["manifest_sha256"], amp_dtype=parent.get("amp_dtype", "float16"), posthoc=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint-a", "checkpoint-b", "index", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh soup output directory; existing results cannot be overwritten")
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("Inherit Comet credentials from the approved server launcher")
    paths = (args.checkpoint_a, args.checkpoint_b)
    a, b = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    validate_parents(a, b, *[json.loads(path.with_name("history.json").read_text()) for path in paths])
    hashes = [sha256(path) for path in paths]
    if hashes[0] == hashes[1]:
        raise ValueError("Two distinct completed training checkpoints are required")
    val, saved = final_validation(args.index, a), a["args"]
    sources = ["ema" if parent.get("ema") else "model" for parent in (a, b)]
    soup = average_state(a[sources[0]], b[sources[1]])
    metadata = {"recipe": "single_weight_soup05", "alpha": .5, "manifest_sha256": a["manifest_sha256"],
                "parent_a_sha256": hashes[0], "parent_b_sha256": hashes[1],
                "parent_a_epoch": a["epoch"], "parent_b_epoch": b["epoch"],
                "parent_a_state": sources[0], "parent_b_state": sources[1],
                "parent_a_path": str(paths[0].resolve()), "parent_b_path": str(paths[1].resolve()),
                "baseline_initialization": a["initialization"], "stage2_val_rows": len(val),
                "epoch_semantics": "parent_a_anchor_only; soup is posthoc and has no trained epoch"}
    set_seed(saved["seed"])
    torch.multiprocessing.set_sharing_strategy("file_system")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = make_source(str(args.data))
    dataset = ManipulationDataset(val, source, make_source(saved["mask_data"]) if saved.get("mask_data") else source,
                                  DatasetConfig(size=saved["size"], train=False, seed=saved["seed"]))
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=device == "cuda",
                        persistent_workers=True, worker_init_fn=seed_worker)
    args.out.mkdir(parents=True, exist_ok=False)
    from comet_ml import Experiment
    experiment = Experiment(project_name="aiijc26-slava-stage2-eda-moe", workspace=os.environ["COMET_WORKSPACE"],
        auto_metric_logging=False, auto_param_logging=False, auto_output_logging=False, log_code=False,
        log_env_details=False, log_env_host=False, log_env_gpu=False, log_env_cpu=False,
        log_git_metadata=False, log_git_patch=False)
    experiment.set_name("b4-warm-soup05")
    try:
        experiment.log_parameters(metadata)
        model = build_model(encoder=saved["encoder"], decoder=saved["decoder"], encoder_weights=None,
                            use_forensic_stem=not saved["no_forensic_stem"], num_experts=1).to(device)
        model.load_state_dict(soup, strict=True)
        if saved.get("channels_last"):
            model = model.to(memory_format=torch.channels_last)
        amp = torch.bfloat16 if a.get("amp_dtype") == "bfloat16" else torch.float16
        stats = collect_val_stats(model, loader, device, np.round(np.arange(.05, .96, .05), 3), amp,
            desc="single-soup05", kind=val["kind"].to_numpy(), channels_last=saved.get("channels_last", False), native_masks=True)
        best = tune_thresholds(stats, cls_thresholds=np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99]),
                               min_areas=np.array([0.]), neg_kinds=None)
        experiment.log_metrics(best)
        experiment.log_parameters({"selected_" + key: best[key] for key in ("threshold", "cls_threshold", "min_area")})
        torch.save(export_soup(a, soup, best, metadata), args.out / "best.pth")
        outputs = {"best.json": best, "comet.json": {"url": experiment.url, "key": experiment.get_key()},
                   "split.json": {"manifest_sha256": a["manifest_sha256"], "val_rows": len(val)},
                   "summary.json": {**metadata, "best": best, "comet_url": experiment.url}}
        for name, value in outputs.items():
            path = args.out / name
            path.write_text(json.dumps(value, indent=2) + "\n")
            experiment.log_asset(str(path))
        print(json.dumps(outputs["summary.json"]), flush=True)
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
