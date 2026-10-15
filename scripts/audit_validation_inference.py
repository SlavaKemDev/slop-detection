"""Replay baseline EMA on its fixed stage2 train-validation, without threshold tuning.

Server launcher: bash scripts/run_comet.sh scripts/audit_validation_inference.py
--checkpoint .../best.pth --index .../index.csv --data ... --out ...
Only inherited Comet variables are used; this script never opens .env or test data.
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
from aic.engine import FPR_AREA_THRESHOLD, seed_worker, set_seed, suppressed_by_gates
from aic.model import build_model
from aic.sources import make_source
from aic.train import aic_from_stats, collect_val_stats
from scripts.evaluate_final_experts import final_validation

CASES = ((1, False), (8, True), (1, True), (8, False))
AIC_REPLAY_TOLERANCE = 0.002


def audit_cases(model, dataset, val, device, best, out, *, num_workers=0,
                amp_dtype=torch.float16, channels_last=False, keep_small_masks=False):
    """Stop after inference defaults agree with the saved validation score."""
    if {"threshold_expert0", "threshold_expert1"}.intersection(best):
        raise ValueError("Unsupported expert thresholds in scalar baseline audit")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    old_deterministic = torch.backends.cudnn.deterministic
    old_benchmark = torch.backends.cudnn.benchmark
    records, reference = [], None
    try:
        for batch_size, deterministic in CASES:
            case = f"b{batch_size}_det{int(deterministic)}"
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = deterministic
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=device.startswith("cuda"),
                                worker_init_fn=seed_worker)
            started = time.monotonic()
            stats = collect_val_stats(model, loader, device, np.array([best["threshold"]]),
                                      amp_dtype, desc=case, kind=val["kind"].to_numpy(),
                                      channels_last=channels_last, native_masks=True)
            if len(stats.label) != len(val) or not np.array_equal(stats.label, val["label"]):
                raise ValueError("Validation rows/labels differ from the fixed manifest order")
            metrics = aic_from_stats(stats, 0, best["cls_threshold"], best["min_area"], neg_kinds=None,
                                     keep_small_masks=keep_small_masks)
            dice, area = stats.dice[:, 0].copy(), stats.area[:, 0].copy()
            suppressed = suppressed_by_gates(stats.cls_prob, area, best["cls_threshold"], best["min_area"],
                                             keep_small_masks=keep_small_masks)
            dice[suppressed], area[suppressed] = 0.0, 0.0
            rows = val[["img_path", "group", "source", "label"]].copy()
            rows["dice"], rows["area"], rows["cls_prob"] = dice, area, stats.cls_prob
            arrays = {k: rows[k].to_numpy(dtype=str if k in ("img_path", "group", "source") else None)
                      for k in rows.columns}
            rows.to_csv(out / f"{case}.csv", index=False)
            np.savez_compressed(out / f"{case}.npz", **arrays)
            if reference is None:
                reference = rows
            difference = {}
            for name in ("dice", "area", "cls_prob"):
                delta = np.abs(rows[name].to_numpy() - reference[name].to_numpy())
                difference[f"{name}_mean_abs"] = float(delta.mean())
                difference[f"{name}_max_abs"] = float(delta.max())
            negative = rows["label"].to_numpy() == 0
            difference["clean_false_alarm_flips"] = int(np.count_nonzero(
                (area[negative] >= FPR_AREA_THRESHOLD)
                != (reference["area"].to_numpy()[negative] >= FPR_AREA_THRESHOLD)))
            record = {"case": case, "batch_size": batch_size, "cudnn_deterministic": deterministic,
                      **metrics, "aic_delta_from_parent": metrics["aic"] - best["aic"],
                      "seconds": round(time.monotonic() - started, 3),
                      "paired_difference_from_b1_det0": difference}
            records.append(record)
            print(json.dumps(record), flush=True)
            if len(records) == 1 and abs(record["aic_delta_from_parent"]) <= AIC_REPLAY_TOLERANCE:
                break
    finally:
        torch.backends.cudnn.deterministic = old_deterministic
        torch.backends.cudnn.benchmark = old_benchmark
    return {"results": records, "skipped_cases": [f"b{b}_det{int(d)}" for b, d in CASES[len(records):]],
            "continuation_aic_tolerance": AIC_REPLAY_TOLERANCE,
            "evaluated_images": len(val) * len(records), "maximum_images": len(val) * len(CASES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--comet-project", default="aiijc26-slava-stage2-eda-moe")
    args = parser.parse_args()
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("Comet variables must be inherited from the server launcher")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use an empty output directory; audit results will not be overwritten")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved, best = checkpoint["args"], checkpoint["best"]
    keep_small_masks = saved.get("keep_small_masks", False)
    if type(keep_small_masks) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    if saved.get("roi_policy") is not None or "roi_coarse" in checkpoint:
        raise ValueError("Unsupported ROI policy in scalar baseline audit")
    if {"threshold_expert0", "threshold_expert1"}.intersection(best):
        raise ValueError("Unsupported expert thresholds in scalar baseline audit")
    if (saved.get("num_experts", 1) != 1 or saved.get("mean_experts", False) is not False or not checkpoint.get("ema")
            or not saved.get("prepared_index") or not saved.get("native_val") or saved.get("limit_val")):
        raise ValueError("Expected the untruncated single-head baseline EMA with native fixed validation")
    if any(not np.isfinite(best[key]) or not 0 <= best[key] <= 1
           for key in ("threshold", "cls_threshold", "min_area", "aic")):
        raise ValueError("Invalid saved baseline thresholds/score")
    val = final_validation(args.index, checkpoint)
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata = {"checkpoint_sha256": digest.hexdigest(), "manifest_sha256": checkpoint["manifest_sha256"],
                "checkpoint_epoch": checkpoint["epoch"], "source_state": "ema", "test_accessed": False,
                "parent_aic": best["aic"], "threshold": best["threshold"],
                "cls_threshold": best["cls_threshold"], "min_area": best["min_area"],
                "stage2_val_rows": len(val), "stage2_val_positive": int(val["label"].sum()),
                "stage2_val_clean": int((val["label"] == 0).sum()), "stage2_val_scenes": val["group"].nunique(),
                "size": saved["size"], "amp_dtype": checkpoint.get("amp_dtype", "float16"),
                "channels_last": saved.get("channels_last", False), "torch_version": torch.__version__,
                "encoder_normalization": saved.get("encoder_normalization", False),
                "forensic_fusion": saved.get("forensic_fusion", False),
                "decoder_channels": list(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
                "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}
    if keep_small_masks:
        metadata["keep_small_masks"] = True
    set_seed(saved["seed"])
    torch.multiprocessing.set_sharing_strategy("file_system")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metadata["device"] = device
    model = build_model(encoder=saved["encoder"], decoder=saved["decoder"], encoder_weights=None,
                        use_forensic_stem=not saved["no_forensic_stem"], num_experts=1,
                        encoder_normalization=saved.get("encoder_normalization", False),
                        forensic_fusion=saved.get("forensic_fusion", False),
                        decoder_channels=tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
                        img_size=saved["size"] if saved.get("forensic_fusion", False) else None)
    model.load_state_dict(checkpoint["ema"], strict=True)
    model = model.to(device).eval()
    if saved.get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    source = make_source(args.data)
    mask_source = make_source(saved["mask_data"]) if saved.get("mask_data") else source
    dataset = ManipulationDataset(val, source, mask_source,
                                  DatasetConfig(size=saved["size"], train=False, seed=saved["seed"]))
    from comet_ml import Experiment
    experiment = Experiment(project_name=args.comet_project, workspace=os.environ["COMET_WORKSPACE"],
                            auto_metric_logging=False, auto_param_logging=False,
                            log_code=False, log_env_details=False, log_env_host=False)
    experiment.set_name("baseline-native-val-inference-audit")
    experiment.log_parameters(metadata)
    try:
        report = audit_cases(model, dataset, val, device, best, args.out, num_workers=args.num_workers,
                             amp_dtype=torch.bfloat16 if metadata["amp_dtype"] == "bfloat16" else torch.float16,
                             channels_last=metadata["channels_last"], keep_small_masks=keep_small_masks)
        report.update(metadata)
        report["comet_url"] = experiment.url
        for step, record in enumerate(report["results"]):
            metrics = {k: v for k, v in record.items() if isinstance(v, (float, int))}
            metrics.update(record["paired_difference_from_b1_det0"])
            experiment.log_metrics({f"{record['case']}/{k}": v for k, v in metrics.items()}, step=step)
        path = args.out / "audit.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for asset in sorted(args.out.iterdir()):
            experiment.log_asset(str(asset))
        print(json.dumps({"audit": str(path), "comet_url": experiment.url,
                          "evaluated_images": report["evaluated_images"],
                          "skipped_cases": report["skipped_cases"]}), flush=True)
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
