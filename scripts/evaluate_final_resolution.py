"""Evaluate only full-frame 832 inference of the completed warm B4@768 best EMA.

Run through the approved server Comet launcher. No training, test access,
downloads, .env reads or configurable resolution sweep.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import DatasetConfig, ManipulationDataset
from aic.engine import collect_val_stats, seed_worker, set_seed
from aic.sources import make_source
from scripts.evaluate_final_experts import final_validation
from scripts.evaluate_final_roi import MASK_THRESHOLDS, PARENT_SHA256, validate_roi_parent
from scripts.evaluate_final_thresholds import CLASS_THRESHOLDS, evaluate_policies, export_checkpoint, frozen_model
from scripts.log_final_submission import sha256

INFERENCE_SIZE = 832


def resolution_parent(parent, history, digest):
    # The exact same completed SHA/EMA and legacy B4 architecture guard as the ROI control.
    validate_roi_parent(parent, history, digest)
    if parent["epoch"] != 5:
        raise ValueError("Resolution832 requires the frozen warm-best epoch5 anchor")
    return {**parent, "args": {**parent["args"], "size": INFERENCE_SIZE}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "index", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh resolution832 output directory; results cannot be overwritten")
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("Inherit Comet credentials from the approved server launcher")
    parent = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    digest = sha256(args.checkpoint)
    history = json.loads(args.checkpoint.with_name("history.json").read_text())
    candidate = resolution_parent(parent, history, digest)
    val, saved = final_validation(args.index, parent), candidate["args"]
    state = parent["ema"]
    metadata = dict(recipe="single_resolution832", parent_checkpoint=str(args.checkpoint.resolve()),
        parent_checkpoint_sha256=digest, parent_epoch=parent["epoch"], source_state="ema",
        parent_training_size=768, inference_size=INFERENCE_SIZE, inference_passes=1,
        strict_model_gflops=98.600911424, h100_latency_measured=False,
        parent_saved_best=parent["best"], manifest_sha256=parent["manifest_sha256"], stage2_val_rows=len(val),
        evaluated_thresholds=MASK_THRESHOLDS.tolist(), cls_grid=CLASS_THRESHOLDS.tolist(), min_area_grid=[0.],
        reference_semantics="832 at parent gates; saved 768 score is a different forward, not a same-pass replay",
        epoch_semantics="parent_epoch5_anchor_only; inference resolution change has no training epoch",
        test_accessed=False)
    set_seed(saved["seed"])
    torch.multiprocessing.set_sharing_strategy("file_system")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = make_source(str(args.data))
    dataset = ManipulationDataset(val, source, make_source(saved["mask_data"]) if saved.get("mask_data") else source,
        DatasetConfig(size=INFERENCE_SIZE, train=False, seed=saved["seed"]))
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=device == "cuda",
                        persistent_workers=True, worker_init_fn=seed_worker)
    args.out.mkdir(parents=True, exist_ok=False)
    from comet_ml import Experiment
    experiment = Experiment(project_name="aiijc26-slava-stage2-eda-moe", workspace=os.environ["COMET_WORKSPACE"],
        auto_metric_logging=False, auto_param_logging=False, auto_output_logging=False, log_code=False,
        log_env_details=False, log_env_host=False, log_env_gpu=False, log_env_cpu=False,
        log_git_metadata=False, log_git_patch=False)
    experiment.set_name("b4-768-single-warm-resolution832")
    try:
        experiment.log_parameters({**metadata, "amp_dtype": parent.get("amp_dtype", "float16"),
                                   "channels_last": saved.get("channels_last", False)})
        model = frozen_model(candidate, state, device)
        amp = torch.bfloat16 if parent.get("amp_dtype") == "bfloat16" else torch.float16
        stats = collect_val_stats(model, loader, device, MASK_THRESHOLDS, amp, desc="fixed-resolution832",
            kind=val["kind"].to_numpy(), channels_last=saved.get("channels_last", False), native_masks=True)
        result = evaluate_policies(stats, parent["best"])
        summary = {**metadata, "best": result["best"], "resolution832_at_parent_gates": result["reference"],
            "per_threshold": result["per_threshold"], "comet_url": experiment.url,
            "delta_aic_vs_parent_saved_768": result["best"]["aic"] - parent["best"]["aic"],
            "threshold_tuning_delta_at832": result["delta_aic_same_pass"]}
        for name, policy in (("best", result["best"]), ("resolution832_at_parent_gates", result["reference"])):
            experiment.log_metrics({name + "/" + key: value for key, value in policy.items()})
        experiment.log_metric("delta_aic_vs_parent_saved_768", summary["delta_aic_vs_parent_saved_768"])
        for step, row in enumerate(result["per_threshold"]):
            experiment.log_metrics({"per_threshold/" + key: value for key, value in row.items()}, step=step)
        torch.save(export_checkpoint(candidate, state, result["best"], metadata), args.out / "best.pth")
        np.savez_compressed(args.out / "validation_stats.npz", thresholds=stats.thresholds, dice=stats.dice,
            area=stats.area, label=stats.label, cls_prob=stats.cls_prob,
            group=val["group"].to_numpy(dtype=str), img_path=val["img_path"].to_numpy(dtype=str),
            source=val["source"].to_numpy(dtype=str), kind=val["kind"].to_numpy(dtype=str),
            gt_area_frac=val["area_frac"].to_numpy(dtype=float))
        experiment.log_asset(str(args.out / "validation_stats.npz"))
        outputs = {"best.json": result["best"], "summary.json": summary,
            "comet.json": {"url": experiment.url, "key": experiment.get_key()},
            "split.json": {"manifest_sha256": parent["manifest_sha256"], "val_rows": len(val)}}
        for name, value in outputs.items():
            path = args.out / name
            path.write_text(json.dumps(value, indent=2) + "\n")
            experiment.log_asset(str(path))
        print(json.dumps(summary), flush=True)
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
