"""Compare scalar/calibrated RGB routing, each head and a soup on fixed stage2 validation.

Run after committing/pushing, on the agreed server with Comet variables already
loaded by the launching process. No training, test access or .env reading.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import DatasetConfig, ManipulationDataset
from aic.engine import (aic_from_stats, collect_val_stats, expert_mask_thresholds, seed_worker, set_seed,
                        tune_expert_thresholds, tune_thresholds)
from aic.model import build_model, mean_experts_enabled
from aic.sources import make_source

POLICIES = ("rgb_hard", "head0", "head1", "soup05", "rgb_calibrated")
FROZEN_MANIFEST = "2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329"


def validate_small_mask_parent(checkpoint: dict, history: list) -> None:
    # Local import: the scalar evaluator imports final_validation from this module.
    from scripts.evaluate_final_thresholds import validate_parent
    validate_parent(checkpoint, history=history, allow_advanced=True)
    saved = checkpoint["args"]
    expected = dict(encoder="tu-maxvit_tiny_tf_512.in1k", decoder="unet", size=576, epochs=6,
        num_experts=2, no_forensic_stem=False, encoder_normalization=True, forensic_fusion=True,
        positive_only_dice=True, channels_last=True)
    if (any(saved.get(key) != value for key, value in expected.items())
            or tuple(saved.get("decoder_channels", ())) != (64, 32, 16, 8, 8)
            or checkpoint["manifest_sha256"] != FROZEN_MANIFEST or not checkpoint.get("ema")
            or checkpoint.get("amp_dtype") != "bfloat16"
            or checkpoint.get("posthoc") or saved.get("roi_policy") is not None or "roi_coarse" in checkpoint
            or saved.get("native_crop", False) or saved.get("v5_core_loss", False)
            or mean_experts_enabled(saved, checkpoint["best"])):
        raise ValueError("Require the completed6 fixed MaxViT576 fusion/slim two-expert EMA without ROI/posthoc/v5")


def convert_expert_state(state: dict, policy: str) -> dict:
    """Remove routing; retain the shared encoder/classifier and one decoder/head."""
    if policy not in ("head0", "head1", "soup05"):
        raise ValueError(f"Unknown single-head policy: {policy}")
    converted = {}
    for key, value in state.items():
        if key.startswith(("router.", "extra_decoders.", "extra_segmentation_heads.")):
            continue
        paired_key = None
        for prefix, extra in (("net.decoder.", "extra_decoders.0."),
                              ("net.segmentation_head.", "extra_segmentation_heads.0.")):
            if key.startswith(prefix):
                paired_key = extra + key[len(prefix):]
                break
        if paired_key is not None:
            other = state[paired_key]
            if value.shape != other.shape or value.dtype != other.dtype:
                raise ValueError(f"Incompatible expert tensors: {key}")
            if policy == "head1":
                value = other
            elif policy == "soup05" and value.dtype.is_floating_point:
                value = (value + other) * 0.5
        converted[key] = value.clone()
    return converted


def export_checkpoint(parent: dict, policy: str, best: dict, metadata: dict) -> dict:
    """Predict-compatible deployment weights; optimizer state belongs to the parent."""
    source = "ema" if parent.get("ema") else "model"
    state = parent[source]
    mean_experts = policy == "probmean05"
    if mean_experts and metadata.get("keep_small_masks") is not True:
        raise ValueError("probmean05 requires the explicit small-mask sweep")
    routed = policy in ("rgb_hard", "rgb_calibrated") or mean_experts
    if policy == "rgb_calibrated" and expert_mask_thresholds(best, 2) is None:
        raise ValueError("Calibrated policy requires both expert mask thresholds")
    if not routed:
        state = convert_expert_state(state, policy)
    saved = {**parent["args"], "num_experts": 2 if routed else 1}
    if type(metadata.get("keep_small_masks", False)) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    if metadata.get("keep_small_masks", False):
        saved["keep_small_masks"] = True
    if mean_experts:
        saved["mean_experts"] = True
        mean_experts_enabled(saved, best)
    return {
        "epoch": parent["epoch"], "model": state, "ema": None,
        "args": saved,
        "best": best, "manifest_sha256": parent["manifest_sha256"],
        "amp_dtype": parent.get("amp_dtype", "float16"),
        "posthoc": {**metadata, "policy": policy, "source_state": source,
                    "soup_alpha": 0.5 if policy == "soup05" else None},
    }


def export_policy_run(parent: dict, policy: str, best: dict, metadata: dict, out: Path, comet: dict) -> Path:
    """Save one evaluated policy as a run usable by predict and submission logging."""
    if policy not in POLICIES and not (policy == "probmean05" and metadata.get("keep_small_masks") is True):
        raise ValueError(f"Unknown export policy: {policy}")
    directory = out / policy
    directory.mkdir()  # Never overwrite a previous policy or its checkpoints.
    temporary = directory / "best.pth.tmp"
    torch.save(export_checkpoint(parent, policy, best, metadata), temporary)
    temporary.replace(directory / "best.pth")
    (directory / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    (directory / "split.json").write_text(json.dumps({"manifest_sha256": parent["manifest_sha256"],
                                                     "val_rows": metadata["stage2_val_rows"]}, indent=2), encoding="utf-8")
    (directory / "comet.json").write_text(json.dumps(comet, indent=2), encoding="utf-8")
    return directory


def final_validation(index_path: Path, checkpoint: dict) -> pd.DataFrame:
    digest = hashlib.sha256(index_path.read_bytes()).hexdigest()
    if digest != checkpoint.get("manifest_sha256"):
        raise ValueError("Manifest SHA256 differs from the training checkpoint")
    index = pd.read_csv(index_path, keep_default_na=False)
    if index.groupby("group")["split"].nunique().max() > 1:
        raise ValueError("train/validation group leakage")
    if index.groupby("img_path")["split"].nunique().max() > 1:
        raise ValueError("train/validation image leakage")
    val = index[index["split"].eq("val") & index["stage"].eq("stage2")].copy().reset_index(drop=True)
    if set(val["label"]) != {0, 1}:
        raise ValueError("Stage2 validation must contain both native positives and clean images")
    val["expert"] = np.where(val["label"] == 0, -1, val["source"].str.startswith("flux").astype(int))
    val.loc[val["mask_path"] == "", "mask_path"] = None
    if checkpoint["args"].get("preprocessed"):
        val["recompress"] = 0
    return val


def select_winner(results: list[dict], baseline: dict | None = None) -> dict:
    winner = max(results, key=lambda record: record["aic"])
    if baseline is not None and baseline["aic"] >= winner["aic"]:
        return {"policy": "baseline", **baseline}
    return winner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--comet-project", default="aiijc26-slava-stage2-eda-moe")
    parser.add_argument("--baseline-result", type=Path,
                        help="single-model best.json with adjacent split.json from the same manifest")
    parser.add_argument("--export-all", action="store_true",
                        help="export all evaluated policies into separate predict-compatible run directories")
    parser.add_argument("--keep-small-masks", action="store_true",
                        help="Fixed completed MaxViT576 MoE sweep with the saved small-mask class gate")
    args = parser.parse_args()
    policies = (*POLICIES[:-1], "probmean05", POLICIES[-1]) if args.keep_small_masks else POLICIES
    if args.keep_small_masks and (args.out.exists() or args.baseline_result):
        raise ValueError("Small-mask sweep requires a fresh output and no external baseline-result")
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("COMET_API_KEY and COMET_WORKSPACE must be loaded by the server launcher")
    if (args.out / "winner.pth").exists() or (args.out / "comparison.json").exists():
        raise FileExistsError("Use a new output directory; existing comparison/export will not be overwritten")
    if args.export_all and any((args.out / policy).exists() for policy in policies):
        raise FileExistsError("Use a new output directory; existing policy runs will not be overwritten")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved = checkpoint["args"]
    if mean_experts_enabled(saved, checkpoint.get("best")):
        raise ValueError("Expert sweep requires the original routed parent, not a probability-mean export")
    if saved.get("num_experts") != 2 or not saved.get("prepared_index"):
        raise ValueError("Expected a two-expert checkpoint trained on the fixed final manifest")
    if args.keep_small_masks:
        validate_small_mask_parent(checkpoint, json.loads(args.checkpoint.with_name("history.json").read_text()))
        if not torch.cuda.is_available():
            raise RuntimeError("Run the full small-mask sweep only on the agreed CUDA server")
    val = final_validation(args.index, checkpoint)
    if args.keep_small_masks and len(val) != 2353:
        raise ValueError("Require all2353 fixed native stage2 validation rows")
    baseline = None
    if args.baseline_result:
        baseline_best = json.loads(args.baseline_result.read_text())
        baseline_split = json.loads(args.baseline_result.with_name("split.json").read_text())
        if baseline_split.get("manifest_sha256") != checkpoint["manifest_sha256"]:
            raise ValueError("Baseline uses a different validation manifest")
        if not 0 <= baseline_best["aic"] <= 1:
            raise ValueError("Invalid baseline AIC")
        baseline = {"aic": baseline_best["aic"], "result_path": str(args.baseline_result.resolve())}
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    thresholds = np.r_[np.round(np.arange(0.05, 0.96, 0.05), 3), .975, .99, .995, .999]
    metadata = {"parent_checkpoint": str(args.checkpoint.resolve()),
                "parent_checkpoint_sha256": digest.hexdigest(), "parent_epoch": checkpoint["epoch"],
                "source_state": "ema" if checkpoint.get("ema") else "model",
                "encoder_normalization": saved.get("encoder_normalization", False),
                "forensic_fusion": saved.get("forensic_fusion", False),
                "decoder_channels": list(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
                "manifest_sha256": checkpoint["manifest_sha256"], "mask_threshold_grid": thresholds.tolist(),
                "stage2_val_rows": len(val),
                "stage2_val_positives": int(val["label"].sum()),
                "stage2_val_clean": int((val["label"] == 0).sum())}
    if args.keep_small_masks:
        metadata.update(recipe="moe_small_mask_posthoc", keep_small_masks=True, class_gate_min_candidate_area=.01,
            scalar_policy_candidates=23*13, calibrated_policy_candidates=23*23*13,
            selection_scope="same held-out train fold; conditional on selected checkpoint and recipe")
    set_seed(saved["seed"])
    torch.multiprocessing.set_sharing_strategy("file_system")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if checkpoint.get("amp_dtype") == "bfloat16" else torch.float16
    source = make_source(args.data)
    mask_source = make_source(saved["mask_data"]) if saved.get("mask_data") else source
    dataset = ManipulationDataset(val, source, mask_source,
                                  DatasetConfig(size=saved["size"], train=False, seed=saved["seed"]))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device == "cuda",
                        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker)
    args.out.mkdir(parents=True, exist_ok=True)
    from comet_ml import Experiment
    experiment = Experiment(project_name=args.comet_project, workspace=os.environ["COMET_WORKSPACE"],
                            auto_metric_logging=False, auto_param_logging=False, auto_output_logging=False,
                            log_code=False, log_env_details=False, log_env_host=False, log_env_gpu=False,
                            log_env_cpu=False, log_git_metadata=False, log_git_patch=False)
    experiment.set_name("maxvit-moe-small-mask-posthoc" if args.keep_small_masks else "posthoc-expert-sweep")
    experiment.log_parameters({**metadata, "size": saved["size"], "batch_size": args.batch_size,
                               "amp_dtype": checkpoint.get("amp_dtype", "float16"), "export_all": args.export_all})
    if baseline is not None:
        experiment.log_metric("baseline/aic", baseline["aic"])
    results, hard_stats, hard_routes = [], None, None
    shared_gates = dict(cls_thresholds=np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99]),
                        min_areas=np.array([0.0] if args.keep_small_masks else [0.0, 0.0001, 0.0005]))
    if args.keep_small_masks:
        shared_gates["keep_small_masks"] = True
    try:
        for step, policy in enumerate(policies):
            started = time.monotonic()
            if policy == "rgb_calibrated":
                stats = hard_stats
                best = tune_expert_thresholds(stats, hard_routes, **shared_gates)
            else:
                candidate = export_checkpoint(checkpoint, policy, {}, metadata)
                model = build_model(encoder=saved["encoder"], decoder=saved["decoder"],
                                    encoder_weights=None, use_forensic_stem=not saved["no_forensic_stem"],
                                    num_experts=candidate["args"]["num_experts"],
                                    encoder_normalization=saved.get("encoder_normalization", False),
                                    forensic_fusion=saved.get("forensic_fusion", False),
                                    decoder_channels=tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
                                    img_size=saved["size"] if saved.get("forensic_fusion", False) else None,
                                    **({"mean_experts": True} if mean_experts_enabled(candidate["args"], candidate["best"]) else {}))
                model.load_state_dict(candidate["model"])
                model = model.to(device)
                if saved.get("channels_last"):
                    model = model.to(memory_format=torch.channels_last)
                captured, hook = [], None
                if policy == "rgb_hard":
                    hook = model.router.register_forward_hook(
                        lambda module, inputs, output: captured.append(output.detach().argmax(1).cpu().numpy()))
                try:
                    stats = collect_val_stats(model, loader, device, thresholds,
                                              amp_dtype, desc=policy, kind=val["kind"].to_numpy(),
                                              channels_last=saved.get("channels_last", False), native_masks=True)
                finally:
                    if hook is not None:
                        hook.remove()
                if policy == "rgb_hard":
                    hard_stats, hard_routes = stats, np.concatenate(captured)
                if args.keep_small_masks:
                    if (stats.dice.shape != (len(val), 23) or stats.area.shape != stats.dice.shape
                            or stats.cls_prob.shape != (len(val),) or not np.array_equal(stats.label, val["label"])
                            or not np.array_equal(stats.thresholds, thresholds)
                            or not all(np.isfinite(value).all() for value in (stats.dice, stats.area, stats.cls_prob))):
                        raise ValueError("Require finite native statistics aligned with the fixed validation rows")
                    if policy == "rgb_hard":
                        if hard_routes.shape != (len(val),) or not np.isin(hard_routes, (0, 1)).all():
                            raise ValueError("RGB routes must align with all native validation rows")
                        ti = np.flatnonzero(stats.thresholds == checkpoint["best"]["threshold"])
                        if len(ti) != 1:
                            raise ValueError("Saved scalar mask threshold must occur in the fixed grid")
                        reference = {**aic_from_stats(stats, int(ti[0]), checkpoint["best"]["cls_threshold"],
                                                   checkpoint["best"]["min_area"], None),
                                     **{key: checkpoint["best"][key] for key in ("threshold", "cls_threshold", "min_area")}}
                        if abs(reference["aic"] - checkpoint["best"]["aic"]) > .002:
                            raise ValueError("Original RGB-hard policy fails saved AIC replay before tuning")
                        metadata["original_reference"] = reference
                        experiment.log_metrics({"reference/" + key: value for key, value in reference.items()})
                    path = args.out / f"{policy}_validation_stats.npz"
                    np.savez_compressed(path, thresholds=stats.thresholds, dice=stats.dice, area=stats.area,
                        label=stats.label, cls_prob=stats.cls_prob, group=val["group"].to_numpy(dtype=str),
                        img_path=val["img_path"].to_numpy(dtype=str), source=val["source"].to_numpy(dtype=str),
                        kind=val["kind"].to_numpy(dtype=str), gt_area_frac=val["area_frac"].to_numpy(dtype=float),
                        **({"rgb_routes": hard_routes} if policy == "rgb_hard" else {}))
                    experiment.log_asset(str(path))
                best = tune_thresholds(stats, neg_kinds=None, **shared_gates)
                del model, candidate
            record = {"policy": policy, **best, **stats.extra, "seconds": round(time.monotonic() - started, 1)}
            results.append(record)
            experiment.log_metrics({f"{policy}/{k}": v for k, v in record.items() if k != "policy"}, step=step)
            if args.export_all:
                export_policy_run(checkpoint, policy, {**best, **stats.extra}, metadata, args.out,
                                  {"url": experiment.url, "key": experiment.get_key()})
            print(json.dumps(record), flush=True)
            del stats
            if device == "cuda":
                torch.cuda.empty_cache()
        winner = select_winner(results, baseline)
        experiment.log_parameters({"winner": winner["policy"]})
        experiment.log_metric("winner/aic", winner["aic"])
        if winner["policy"] != "baseline":
            best = {k: v for k, v in winner.items() if k not in ("policy", "seconds")}
            deployment = export_checkpoint(checkpoint, winner["policy"], best, metadata)
            filename = "best.pth" if args.keep_small_masks else "winner.pth"
            temporary = args.out / (filename + ".tmp")
            torch.save(deployment, temporary)
            temporary.replace(args.out / filename)
        report = {**metadata, "comet_url": experiment.url, "results": results,
                  "baseline": baseline, "winner": winner["policy"],
                  "winner_checkpoint": ("best.pth" if args.keep_small_masks else "winner.pth")
                    if winner["policy"] != "baseline" else None}
        if args.export_all:
            report["policy_checkpoints"] = {policy: f"{policy}/best.pth" for policy in policies}
        path = args.out / "comparison.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        experiment.log_asset(str(path))
        if args.keep_small_masks:
            for name, value in {"best.json": best, "summary.json": report,
                    "comet.json": {"url": experiment.url, "key": experiment.get_key()},
                    "split.json": {"manifest_sha256": checkpoint["manifest_sha256"], "val_rows": len(val)}}.items():
                path = args.out / name
                path.write_text(json.dumps(value, indent=2) + "\n")
                experiment.log_asset(str(path))
        print(json.dumps({"winner": winner["policy"], "aic": winner["aic"], "comet_url": experiment.url}), flush=True)
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
