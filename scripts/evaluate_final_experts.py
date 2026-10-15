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
from aic.engine import (collect_val_stats, expert_mask_thresholds, seed_worker, set_seed,
                        tune_expert_thresholds, tune_thresholds)
from aic.model import build_model
from aic.sources import make_source

POLICIES = ("rgb_hard", "head0", "head1", "soup05", "rgb_calibrated")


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
    routed = policy in ("rgb_hard", "rgb_calibrated")
    if policy == "rgb_calibrated" and expert_mask_thresholds(best, 2) is None:
        raise ValueError("Calibrated policy requires both expert mask thresholds")
    if not routed:
        state = convert_expert_state(state, policy)
    return {
        "epoch": parent["epoch"], "model": state, "ema": None,
        "args": {**parent["args"], "num_experts": 2 if routed else 1},
        "best": best, "manifest_sha256": parent["manifest_sha256"],
        "amp_dtype": parent.get("amp_dtype", "float16"),
        "posthoc": {**metadata, "policy": policy, "source_state": source,
                    "soup_alpha": 0.5 if policy == "soup05" else None},
    }


def export_policy_run(parent: dict, policy: str, best: dict, metadata: dict, out: Path, comet: dict) -> Path:
    """Save one evaluated policy as a run usable by predict and submission logging."""
    if policy not in POLICIES:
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
                        help="export all five evaluated policies into separate predict-compatible run directories")
    args = parser.parse_args()
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("COMET_API_KEY and COMET_WORKSPACE must be loaded by the server launcher")
    if (args.out / "winner.pth").exists() or (args.out / "comparison.json").exists():
        raise FileExistsError("Use a new output directory; existing comparison/export will not be overwritten")
    if args.export_all and any((args.out / policy).exists() for policy in POLICIES):
        raise FileExistsError("Use a new output directory; existing policy runs will not be overwritten")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved = checkpoint["args"]
    if saved.get("num_experts") != 2 or not saved.get("prepared_index"):
        raise ValueError("Expected a two-expert checkpoint trained on the fixed final manifest")
    val = final_validation(args.index, checkpoint)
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
                            auto_metric_logging=False, auto_param_logging=False,
                            log_code=False, log_env_details=False, log_env_host=False)
    experiment.set_name("posthoc-expert-sweep")
    experiment.log_parameters({**metadata, "size": saved["size"], "batch_size": args.batch_size,
                               "amp_dtype": checkpoint.get("amp_dtype", "float16"), "export_all": args.export_all})
    if baseline is not None:
        experiment.log_metric("baseline/aic", baseline["aic"])
    results, hard_stats, hard_routes = [], None, None
    shared_gates = dict(cls_thresholds=np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99]),
                        min_areas=np.array([0.0, 0.0001, 0.0005]))
    try:
        for step, policy in enumerate(POLICIES):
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
                                    img_size=saved["size"] if saved.get("forensic_fusion", False) else None)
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
            temporary = args.out / "winner.pth.tmp"
            torch.save(deployment, temporary)
            temporary.replace(args.out / "winner.pth")
        report = {**metadata, "comet_url": experiment.url, "results": results,
                  "baseline": baseline, "winner": winner["policy"],
                  "winner_checkpoint": "winner.pth" if winner["policy"] != "baseline" else None}
        if args.export_all:
            report["policy_checkpoints"] = {policy: f"{policy}/best.pth" for policy in POLICIES}
        path = args.out / "comparison.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        experiment.log_asset(str(path))
        print(json.dumps({"winner": winner["policy"], "aic": winner["aic"], "comet_url": experiment.url}), flush=True)
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
