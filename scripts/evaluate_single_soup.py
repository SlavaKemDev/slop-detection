"""Evaluate a fixed 50/50 soup of completed B4 or matched MaxViT warm parents.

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
from aic.sources import make_source
from scripts.evaluate_final_experts import final_validation
from scripts.evaluate_final_thresholds import CLASS_THRESHOLDS, TAIL, frozen_model
from scripts.log_final_submission import sha256

MANIFEST_SHA256 = "2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329"
MAXVIT_PARENT_SHA256 = "eec0137d859d7ffc301a9fc9c2d079e7811b882df07c4ec59a2ecbaec72db9e3"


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


def validate_parents(a: dict, b: dict, history_a: list, history_b: list,
                     keep_small_masks: bool = False) -> None:
    """Accept legacy B4 or exactly the predeclared MaxViT control/v5-core pair."""
    if type(keep_small_masks) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    if not a.get("manifest_sha256") or a["manifest_sha256"] != b.get("manifest_sha256"):
        raise ValueError("Soup parents use different training manifests")
    maxvit = a["args"].get("encoder") == "tu-maxvit_tiny_tf_512.in1k"
    expected_architecture = (("tu-maxvit_tiny_tf_512.in1k", "unet", 576, False, 1, True, True, (64, 32, 16, 8, 8))
                            if maxvit else ("timm-efficientnet-b4", "unet", 768, False, 1, False, False, (256, 128, 64, 32, 16)))
    if maxvit and not keep_small_masks:
        raise ValueError("The fixed MaxViT soup requires --keep-small-masks")
    for parent, history in ((a, history_a), (b, history_b)):
        saved = parent["args"]
        architecture = (saved.get("encoder"), saved.get("decoder"), saved.get("size"), saved.get("no_forensic_stem"),
                        saved.get("num_experts", 1), saved.get("encoder_normalization", False), saved.get("forensic_fusion", False),
                        tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))))
        if architecture != expected_architecture:
            raise ValueError("Soup requires the matching fixed single-head B4@768 or MaxViT@576 architecture")
        if (not saved.get("prepared_index") or not saved.get("native_val")
                or saved.get("limit_train") or saved.get("limit_val") or parent.get("posthoc")
                or saved.get("roi_policy") is not None or "roi_coarse" in parent
                or type(saved.get("keep_small_masks", False)) is not bool or saved.get("keep_small_masks", False)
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
    if maxvit:
        expected = dict(epochs=6, epoch_samples=16000, batch_size=8, num_workers=6, seed=42,
            channels_last=True, preprocessed=False, mask_data=None, positive_only_dice=True,
            lr=.00003, encoder_lr_scale=1., ema_decay=.99, stage2_fraction=.75, neg_fraction=.3,
            aug_preset="base", stage2_aug_preset="lightfreq", native_crop=False, roi_warm_start=False,
            bce_weight=1., dice_weight=1., cls_weight=.5, focal=False, weight_decay=.01, warmup_ratio=.05,
            stage1_official_neg_fraction=None)
        for parent in (a, b):
            saved = parent["args"]
            if (any(saved.get(key, False if value is False else None) != value for key, value in expected.items())
                    or parent["manifest_sha256"] != MANIFEST_SHA256 or parent.get("amp_dtype") != "bfloat16"
                    or not parent.get("ema") or type(saved.get("v5_core_loss", False)) is not bool):
                raise ValueError("Require the completed fixed MaxViT576 control/v5-core warm recipe and EMA")
        if (lineage != (MAXVIT_PARENT_SHA256, 12, "ema")
                or a["args"].get("v5_core_loss", False) == b["args"].get("v5_core_loss", False)):
            raise ValueError("MaxViT soup requires one control and one v5-core child of the exact base EMA12")


def export_soup(parent: dict, state: dict, best: dict, metadata: dict) -> dict:
    saved = dict(parent["args"])
    keep_small_masks = metadata.get("keep_small_masks", False)
    if type(keep_small_masks) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    if keep_small_masks:
        saved["keep_small_masks"] = True
    return dict(epoch=parent["epoch"], model=state, ema=None, args=saved, best=best,
                manifest_sha256=parent["manifest_sha256"], amp_dtype=parent.get("amp_dtype", "float16"), posthoc=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint-a", "checkpoint-b", "index", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--keep-small-masks", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh soup output directory; existing results cannot be overwritten")
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("Inherit Comet credentials from the approved server launcher")
    paths = (args.checkpoint_a, args.checkpoint_b)
    a, b = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    validate_parents(a, b, *[json.loads(path.with_name("history.json").read_text()) for path in paths],
                     keep_small_masks=args.keep_small_masks)
    hashes = [sha256(path) for path in paths]
    if hashes[0] == hashes[1]:
        raise ValueError("Two distinct completed training checkpoints are required")
    val, saved = final_validation(args.index, a), a["args"]
    maxvit = saved["encoder"] == "tu-maxvit_tiny_tf_512.in1k"
    if maxvit and len(val) != 2353:
        raise ValueError("The fixed MaxViT soup requires all 2353 native stage2 validation rows")
    thresholds = np.round(np.arange(.05, .96, .05), 3)
    if args.keep_small_masks:
        thresholds = np.unique(np.r_[thresholds, TAIL])
    sources = ["ema" if parent.get("ema") else "model" for parent in (a, b)]
    soup = average_state(a[sources[0]], b[sources[1]])
    metadata = {"recipe": "single_weight_soup05", "alpha": .5, "manifest_sha256": a["manifest_sha256"],
                "parent_a_sha256": hashes[0], "parent_b_sha256": hashes[1],
                "parent_a_epoch": a["epoch"], "parent_b_epoch": b["epoch"],
                "parent_a_state": sources[0], "parent_b_state": sources[1],
                "parent_a_path": str(paths[0].resolve()), "parent_b_path": str(paths[1].resolve()),
                "baseline_initialization": a["initialization"], "stage2_val_rows": len(val),
                "epoch_semantics": "parent_a_anchor_only; soup is posthoc and has no trained epoch"}
    if args.keep_small_masks:
        metadata.update(keep_small_masks=True, class_gate_min_candidate_area=.01,
                        evaluated_thresholds=thresholds.tolist(), cls_grid=CLASS_THRESHOLDS.tolist(), min_area_grid=[0.])
    if maxvit:
        metadata.update(parent_a_v5_core_loss=saved.get("v5_core_loss", False),
                        parent_b_v5_core_loss=b["args"].get("v5_core_loss", False),
                        architecture_recipe="maxvit576_control_v5_core", strict_model_gflops=93.005325888,
                        h100_latency_measured=False)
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
    experiment.set_name("maxvit-576-control-v5-core-soup05" if maxvit else "b4-warm-soup05")
    try:
        experiment.log_parameters({**metadata, "encoder": saved["encoder"], "size": saved["size"],
            "decoder_channels": saved.get("decoder_channels", [256, 128, 64, 32, 16]),
            "encoder_normalization": saved.get("encoder_normalization", False),
            "forensic_fusion": saved.get("forensic_fusion", False),
            "channels_last": saved.get("channels_last", False), "amp_dtype": a.get("amp_dtype", "float16")})
        model = frozen_model(a, soup, device)
        amp = torch.bfloat16 if a.get("amp_dtype") == "bfloat16" else torch.float16
        stats = collect_val_stats(model, loader, device, thresholds, amp,
            desc="single-soup05", kind=val["kind"].to_numpy(), channels_last=saved.get("channels_last", False), native_masks=True)
        if (stats.dice.shape != (len(val), len(thresholds)) or stats.area.shape != stats.dice.shape
                or stats.label.shape != (len(val),) or stats.cls_prob.shape != (len(val),)
                or not np.array_equal(stats.thresholds, thresholds)
                or not np.array_equal(stats.label, val["label"].to_numpy())
                or not all(np.isfinite(value).all() for value in
                           (stats.thresholds, stats.dice, stats.area, stats.label, stats.cls_prob))):
            raise ValueError("Soup validation statistics must be finite and aligned with the native manifest")
        best = tune_thresholds(stats, cls_thresholds=CLASS_THRESHOLDS, min_areas=np.array([0.]), neg_kinds=None,
                               keep_small_masks=args.keep_small_masks)
        experiment.log_metrics(best)
        experiment.log_parameters({"selected_" + key: best[key] for key in ("threshold", "cls_threshold", "min_area")})
        torch.save(export_soup(a, soup, best, metadata), args.out / "best.pth")
        np.savez_compressed(args.out / "validation_stats.npz", thresholds=stats.thresholds, dice=stats.dice,
            area=stats.area, label=stats.label, cls_prob=stats.cls_prob,
            group=val["group"].to_numpy(dtype=str), img_path=val["img_path"].to_numpy(dtype=str),
            source=val["source"].to_numpy(dtype=str), kind=val["kind"].to_numpy(dtype=str),
            gt_area_frac=val["area_frac"].to_numpy(dtype=float))
        experiment.log_asset(str(args.out / "validation_stats.npz"))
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
