"""Calibrate one frozen completed model on fixed native stage2 validation.

The tail grid is fixed before evaluation. Run only on the agreed server through
the Comet launcher: no training, downloads, test access or .env reading.
The default tail is single-head; the opt-in small-mask gate also supports scalar MoE/dual ROI.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import DatasetConfig, ManipulationDataset
from aic.engine import aic_from_stats, collect_val_stats, seed_worker, set_seed, tune_thresholds
from aic.model import build_model, mean_experts_enabled
from aic.roi import ROI_MANIFEST_SHA256, infer_native_roi_pair, load_roi_coarse, validate_roi_bundle
from aic.sources import make_source
from scripts.evaluate_final_experts import final_validation
from scripts.log_final_submission import sha256

TAIL = np.array([.95, .975, .99, .995, .999])
CLASS_THRESHOLDS = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99])
REFERENCE_REPLAY_TOLERANCE = .002


def validate_parent(parent: dict, history: list | None = None, summary: dict | None = None,
                    allow_advanced: bool = False, completed_last: bool = False) -> None:
    saved, best = parent["args"], parent["best"]
    if type(saved.get("keep_small_masks", False)) is not bool or saved.get("keep_small_masks", False):
        raise ValueError("Calibration requires an original class-gate parent policy")
    dual_roi = saved.get("roi_policy") is not None or "roi_coarse" in parent
    if dual_roi and (not allow_advanced or validate_roi_bundle(parent) is None):
        raise ValueError("ROI checkpoints require their saved joint policy; scalar threshold-tail is unsupported")
    if completed_last and (not allow_advanced or not dual_roi or saved.get("epochs") != 6
            or type(parent.get("epoch")) is not int or parent["epoch"] != 6 or parent.get("posthoc")
            or not isinstance(parent.get("ema"), dict) or not parent["ema"]):
        raise ValueError("Completed-last calibration requires the full six-epoch trained ROI EMA endpoint")
    experts = saved.get("num_experts", 1)
    if ((experts != 1 and not (allow_advanced and experts == 2)) or not saved.get("prepared_index") or not saved.get("native_val")
            or saved.get("limit_train") or saved.get("limit_val") or not parent.get("manifest_sha256")
            or any(key in best for key in ("threshold_expert0", "threshold_expert1"))):
        raise ValueError("Require a single-head, untruncated prepared/native checkpoint with a manifest")
    if allow_advanced and (dual_roi or experts == 2) and parent["manifest_sha256"] != ROI_MANIFEST_SHA256:
        raise ValueError("Advanced calibration requires the exact frozen final manifest")
    for key in ("threshold", "cls_threshold", "min_area", "aic"):
        value = best.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"Invalid saved validation policy: {key}")
    posthoc = parent.get("posthoc")
    if posthoc and (dual_roi or experts != 1):
        raise ValueError("Advanced calibration requires completed trained checkpoints without posthoc")
    if posthoc:
        if (posthoc.get("recipe") != "single_weight_soup05" or posthoc.get("alpha") != .5
                or parent.get("ema") is not None or not summary
                or summary.get("best") != best
                or any(summary.get(key) != value for key, value in posthoc.items())
                or posthoc.get("manifest_sha256") != parent["manifest_sha256"]
                or posthoc.get("parent_a_epoch") != parent["epoch"]):
            raise ValueError("Only a completed fixed soup with its matching summary is supported as posthoc parent")
        return  # This frozen recipe has no trained epoch/history of its own.
    epochs = saved.get("epochs")
    if completed_last:
        stored = parent.get("history")
        if (not isinstance(history, list) or len(history) != 6 or not isinstance(stored, list) or len(stored) != 6
                or any(not isinstance(row, dict) or type(row.get("epoch")) is not int or row["epoch"] != i
                    or isinstance(row.get("aic"), bool) or not isinstance(row.get("aic"), (int, float))
                    or not np.isfinite(row["aic"]) or not 0 <= row["aic"] <= 1
                    for rows in (history, stored) for i, row in enumerate(rows, 1))
                or [row["aic"] for row in stored] != [row["aic"] for row in history]):
            raise ValueError("Completed-last requires matching full finite adjacent and stored histories1..6")
        for key in ("aic", "dice_pos", "fpr_neg", "threshold", "cls_threshold", "min_area"):
            value = best.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value)
                    or not 0 <= value <= 1 or value != history[-1].get(key) or value != stored[-1].get(key)):
                raise ValueError(f"Completed-last policy must match the actual final history row: {key}")
        return
    if (not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1 or not history
            or [row["epoch"] for row in history] != list(range(1, epochs + 1))):
        raise ValueError("Parent run is incomplete: adjacent history.json must reach its full epoch budget")
    if (not all(np.isfinite(row["aic"]) for row in history)
            or max(history, key=lambda row: row["aic"])["epoch"] != parent["epoch"]
            or best["aic"] != history[parent["epoch"] - 1]["aic"]):
        raise ValueError("Checkpoint must be the completed run's actual best validation epoch")


def evaluate_policies(stats, saved_policy: dict, keep_small_masks: bool = False) -> dict:
    ti = np.flatnonzero(stats.thresholds == saved_policy["threshold"])
    if len(ti) != 1:
        raise ValueError("Validation statistics must include the exact saved mask threshold once")
    gates = {key: saved_policy[key] for key in ("threshold", "cls_threshold", "min_area")}
    reference = {**aic_from_stats(stats, int(ti[0]), gates["cls_threshold"], gates["min_area"], None), **gates}
    policy_reference = {**aic_from_stats(stats, int(ti[0]), gates["cls_threshold"], gates["min_area"], None,
                                       keep_small_masks=keep_small_masks), **gates}
    per_threshold = [tune_thresholds(replace(stats, thresholds=stats.thresholds[i:i+1],
                        dice=stats.dice[:, i:i+1], area=stats.area[:, i:i+1]),
                        cls_thresholds=CLASS_THRESHOLDS, min_areas=np.array([0.]), neg_kinds=None,
                        keep_small_masks=keep_small_masks)
                     for i in range(len(stats.thresholds))]
    tuned = max(per_threshold, key=lambda row: row["aic"])
    best = policy_reference if policy_reference["aic"] >= tuned["aic"] else tuned
    result = {"reference": reference, "tuned_best": tuned, "best": best, "per_threshold": per_threshold,
              "delta_aic_same_pass": best["aic"] - reference["aic"]}
    if keep_small_masks:
        result["policy_reference"] = policy_reference
    return result


def frozen_model(parent: dict, state: dict, device: str):
    """Replay every inference architecture/geometry flag exactly as aic.predict."""
    saved = parent["args"]
    mean_experts = mean_experts_enabled(saved, parent.get("best"))
    model = build_model(encoder=saved["encoder"], decoder=saved["decoder"], encoder_weights=None,
        use_forensic_stem=not saved["no_forensic_stem"], num_experts=saved.get("num_experts", 1),
        encoder_normalization=saved.get("encoder_normalization", False),
        forensic_fusion=saved.get("forensic_fusion", False),
        decoder_channels=tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
        img_size=saved["size"] if saved.get("forensic_fusion", False) else None,
        **({"mean_experts": True} if mean_experts else {}))
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model.to(memory_format=torch.channels_last) if saved.get("channels_last") else model


def export_checkpoint(parent: dict, state: dict, best: dict, metadata: dict) -> dict:
    saved = dict(parent["args"])
    keep_small_masks = metadata.get("keep_small_masks", False)
    if type(keep_small_masks) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    if keep_small_masks:
        saved["keep_small_masks"] = True
    exported = dict(epoch=parent["epoch"], model=state, ema=None, args=saved, best=best,
                manifest_sha256=parent["manifest_sha256"], amp_dtype=parent.get("amp_dtype", "float16"), posthoc=metadata)
    coarse = validate_roi_bundle(parent)
    if coarse is not None:
        if not keep_small_masks:
            raise ValueError("ROI export requires the explicit small-mask policy")
        exported["roi_coarse"] = coarse
        if "initialization" in parent:
            exported["initialization"] = parent["initialization"]
        validate_roi_bundle(exported)
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "index", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--keep-small-masks", action="store_true",
                        help="Apply the class gate only to candidate masks covering at least 1%% of the image")
    parser.add_argument("--completed-last", action="store_true",
                        help="Explicitly calibrate only the completed six-epoch ROI last EMA, not its legacy best epoch")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh threshold output directory; results cannot be overwritten")
    if args.completed_last and not args.keep_small_masks:
        raise ValueError("--completed-last requires --keep-small-masks")
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("Inherit Comet credentials from the approved server launcher")
    parent = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sidecar = "summary.json" if parent.get("posthoc") else "history.json"
    provenance = json.loads(args.checkpoint.with_name(sidecar).read_text())
    validate_parent(parent, allow_advanced=args.keep_small_masks, completed_last=args.completed_last,
                    **{"summary" if parent.get("posthoc") else "history": provenance})
    val, saved = final_validation(args.index, parent), parent["args"]
    if args.completed_last and len(val) != 2353:
        raise ValueError("Completed-last requires all 2353 fixed native stage2 validation rows")
    roi_coarse = validate_roi_bundle(parent) if args.keep_small_masks else None
    source_state = "ema" if parent.get("ema") else "model"
    state, digest = parent[source_state], sha256(args.checkpoint)
    thresholds = np.unique(np.append(TAIL, parent["best"]["threshold"]))
    if args.keep_small_masks:
        thresholds = np.unique(np.r_[np.round(np.arange(.05, .96, .05), 3), thresholds])
    metadata = dict(recipe="single_small_mask_class_gate" if args.keep_small_masks else "single_threshold_tail",
        parent_checkpoint=str(args.checkpoint.resolve()),
        parent_checkpoint_sha256=digest, parent_epoch=parent["epoch"], source_state=source_state,
        parent_posthoc=parent.get("posthoc"), manifest_sha256=parent["manifest_sha256"],
        fixed_tail=TAIL.tolist(), evaluated_thresholds=thresholds.tolist(),
        cls_grid=CLASS_THRESHOLDS.tolist(), min_area_grid=[0.], stage2_val_rows=len(val),
        epoch_semantics="parent_anchor_only; threshold calibration has no trained epoch")
    if args.keep_small_masks:
        metadata.update(keep_small_masks=True, class_gate_min_candidate_area=.01)
        if roi_coarse is not None or saved.get("num_experts", 1) > 1:
            metadata["num_experts"] = saved.get("num_experts", 1)
            metadata["recipe"] = "trained_roi_small_mask_class_gate" if roi_coarse is not None else "moe_small_mask_class_gate"
        if roi_coarse is not None:
            metadata.update(roi_policy=dict(saved["roi_policy"]),
                roi_coarse_source_sha256=roi_coarse["source_checkpoint_sha256"])
    if args.completed_last:
        previous_best = max(provenance, key=lambda row: row["aic"])
        metadata.update(anchor_semantics="completed_last_epoch", previous_best_epoch=previous_best["epoch"],
                        previous_best_aic=previous_best["aic"])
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
    experiment.set_name(args.checkpoint.parent.name + ("-last6" if args.completed_last else "")
                        + ("-small-mask-gate" if args.keep_small_masks else "-threshold-tail"))
    try:
        experiment.log_parameters({**metadata, "encoder": saved["encoder"], "size": saved["size"],
            "decoder_channels": saved.get("decoder_channels", [256, 128, 64, 32, 16]),
            "encoder_normalization": saved.get("encoder_normalization", False),
            "forensic_fusion": saved.get("forensic_fusion", False),
            "channels_last": saved.get("channels_last", False), "amp_dtype": parent.get("amp_dtype", "float16")})
        model = frozen_model(parent, state, device)
        amp = torch.bfloat16 if parent.get("amp_dtype") == "bfloat16" else torch.float16
        native_options = {}
        if roi_coarse is not None:
            coarse_model = load_roi_coarse(roi_coarse, device)
            native_options["native_predict"] = lambda fine, rgb, dev, dtype, nhwc: infer_native_roi_pair(
                coarse_model, fine, rgb, dev, dtype, nhwc)
        stats = collect_val_stats(model, loader, device, thresholds, amp, desc="threshold-tail",
            kind=val["kind"].to_numpy(), channels_last=saved.get("channels_last", False), native_masks=True,
            **native_options)
        result = evaluate_policies(stats, parent["best"], keep_small_masks=args.keep_small_masks)
        if args.keep_small_masks and abs(result["reference"]["aic"] - parent["best"]["aic"]) > REFERENCE_REPLAY_TOLERANCE:
            raise ValueError("Original class-gate reference does not reproduce the saved parent validation score")
        summary = {**metadata, **result, "parent_saved_best": parent["best"], "comet_url": experiment.url,
                   "reference_replay_delta_aic": result["reference"]["aic"] - parent["best"]["aic"]}
        for name in ("reference", "tuned_best", "best") + (("policy_reference",) if args.keep_small_masks else ()):
            experiment.log_metrics({name + "/" + key: value for key, value in result[name].items()})
        for step, row in enumerate(result["per_threshold"]):
            experiment.log_metrics({"per_threshold/" + key: value for key, value in row.items()}, step=step)
        experiment.log_metric("delta_aic_same_pass", result["delta_aic_same_pass"])
        torch.save(export_checkpoint(parent, state, result["best"], metadata), args.out / "best.pth")
        np.savez_compressed(args.out / "validation_stats.npz", thresholds=stats.thresholds, dice=stats.dice,
            area=stats.area, label=stats.label, cls_prob=stats.cls_prob,
            group=val["group"].to_numpy(dtype=str), img_path=val["img_path"].to_numpy(dtype=str))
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
