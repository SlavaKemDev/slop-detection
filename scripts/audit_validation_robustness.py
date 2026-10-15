"""Server-only fixed-gate original/JPEG90/JPEG75 audit on frozen stage2 validation.

Run through scripts/run_comet.sh after review; no training, downloads or test access.
"""
import argparse
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import DatasetConfig, ManipulationDataset
from aic.engine import aic_from_stats, collect_val_stats, seed_worker, set_seed, suppressed_by_gates
from aic.roi import (ROI_MANIFEST_SHA256, infer_native_roi, infer_native_roi_pair,
                     load_roi_coarse, roi_enabled, validate_roi_bundle)
from aic.sources import make_source
from scripts.evaluate_final_thresholds import final_validation, frozen_model
from scripts.log_final_submission import sha256

REGIMES = (("original", None), ("jpeg90", 90), ("jpeg75", 75))
REPLAY_TOLERANCE = .002


class ValidationJpegSource:
    """Re-encode only whitelisted VAL RGB paths, in memory and at native geometry."""
    def __init__(self, source, rgb_paths, quality):
        if quality not in (None, 90, 75):
            raise ValueError("Only original/JPEG90/JPEG75 audit regimes are supported")
        self.source, self.rgb_paths, self.quality = source, frozenset(rgb_paths), quality

    def read(self, path):
        raw = self.source.read(path)
        if self.quality is None or path not in self.rgb_paths:
            return raw
        output = io.BytesIO()
        with Image.open(io.BytesIO(raw)) as image:
            image.convert("RGB").save(output, format="JPEG", quality=self.quality)
        return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "index", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh robustness output directory")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved, best = checkpoint["args"], checkpoint["best"]
    keep_small = saved.get("keep_small_masks", False)
    if type(keep_small) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    if (checkpoint.get("manifest_sha256") != ROI_MANIFEST_SHA256 or not saved.get("prepared_index")
            or not saved.get("native_val") or saved.get("limit_train") or saved.get("limit_val")
            or any(key in best for key in ("threshold_expert0", "threshold_expert1"))):
        raise ValueError("Require the fixed untruncated native stage2 fold and one saved mask threshold")
    if any(type(best.get(key)) not in (int, float) or not np.isfinite(best[key]) or not 0 <= best[key] <= 1
           for key in ("aic", "threshold", "cls_threshold", "min_area")):
        raise ValueError("Invalid frozen validation gates/score")
    val = final_validation(args.index, checkpoint)
    if len(val) != 2353:
        raise ValueError("Require all 2353 frozen stage2 validation rows")
    coarse = validate_roi_bundle(checkpoint)
    use_roi = roi_enabled(saved)
    if not torch.cuda.is_available():
        raise RuntimeError("Run the full audit only on the agreed CUDA server")
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("Inherit Comet credentials from the approved server launcher")
    metadata = dict(recipe="fixed_gate_jpeg_robustness_audit", checkpoint_sha256=sha256(args.checkpoint),
        manifest_sha256=checkpoint["manifest_sha256"], checkpoint_epoch=checkpoint["epoch"],
        source_state="ema" if checkpoint.get("ema") else "model", parent_aic=best["aic"],
        threshold=best["threshold"], cls_threshold=best["cls_threshold"], min_area=best["min_area"],
        keep_small_masks=keep_small, stage2_val_rows=len(val), scenes=int(val["group"].nunique()),
        regimes=dict(REGIMES), test_accessed=False, thresholds_tuned=False,
        roi_policy=saved.get("roi_policy"), num_experts=saved.get("num_experts", 1))
    set_seed(saved["seed"])
    torch.multiprocessing.set_sharing_strategy("file_system")
    model = frozen_model(checkpoint, checkpoint[metadata["source_state"]], "cuda")
    coarse_model = load_roi_coarse(coarse, "cuda") if coarse is not None else None
    native = {}
    if use_roi:
        native["native_predict"] = (lambda fine, rgb, dev, amp, nhwc:
            infer_native_roi_pair(coarse_model, fine, rgb, dev, amp, nhwc)) if coarse_model is not None else infer_native_roi
    base = make_source(str(args.data))
    masks = make_source(saved["mask_data"]) if saved.get("mask_data") else base
    args.out.mkdir(parents=True, exist_ok=False)
    from comet_ml import Experiment
    experiment = Experiment(project_name="aiijc26-slava-stage2-eda-moe", workspace=os.environ["COMET_WORKSPACE"],
        auto_metric_logging=False, auto_param_logging=False, auto_output_logging=False, log_code=False,
        log_env_details=False, log_env_host=False, log_env_gpu=False, log_env_cpu=False,
        log_git_metadata=False, log_git_patch=False)
    experiment.set_name(args.checkpoint.parent.name + "-robustness-audit")
    report = {**metadata, "results": [], "comet_url": experiment.url}
    try:
        experiment.log_parameters(metadata)
        (args.out/"comet.json").write_text(json.dumps(dict(url=experiment.url, key=experiment.get_key())))
        (args.out/"split.json").write_text(json.dumps(dict(manifest_sha256=metadata["manifest_sha256"], val_rows=len(val))))
        for name, quality in REGIMES:
            source = ValidationJpegSource(base, val["img_path"], quality)
            dataset = ManipulationDataset(val, source, masks, DatasetConfig(size=saved["size"], train=False, seed=saved["seed"]))
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=seed_worker)
            stats = collect_val_stats(model, loader, "cuda", np.array([best["threshold"]]),
                torch.bfloat16 if checkpoint.get("amp_dtype") == "bfloat16" else torch.float16,
                desc=name, kind=val["kind"].to_numpy(), channels_last=saved.get("channels_last", False),
                native_masks=True, **native)
            if (stats.dice.shape != (len(val), 1) or stats.area.shape != (len(val), 1)
                    or stats.cls_prob.shape != (len(val),) or not np.array_equal(stats.thresholds, [best["threshold"]])
                    or not np.array_equal(stats.label, val["label"])
                    or any(not np.isfinite(value).all() for value in (stats.dice, stats.area, stats.cls_prob))):
                raise ValueError("Audit statistics differ from the native fixed validation rows")
            metrics = aic_from_stats(stats, 0, best["cls_threshold"], best["min_area"], None, keep_small_masks=keep_small)
            suppressed = suppressed_by_gates(stats.cls_prob, stats.area[:, 0], best["cls_threshold"], best["min_area"], keep_small)
            np.savez_compressed(args.out/(name+".npz"), thresholds=stats.thresholds, dice=stats.dice, area=stats.area,
                cls_prob=stats.cls_prob, label=stats.label, gated_dice=np.where(suppressed, 0., stats.dice[:, 0]),
                gated_area=np.where(suppressed, 0., stats.area[:, 0]), group=val["group"].to_numpy(dtype=str),
                source=val["source"].to_numpy(dtype=str), img_path=val["img_path"].to_numpy(dtype=str))
            record = dict(regime=name, jpeg_quality=quality, **metrics, delta_aic_from_saved=metrics["aic"]-best["aic"])
            report["results"].append(record)
            if name == "original":
                report["original_replay_pass"] = abs(record["delta_aic_from_saved"]) <= REPLAY_TOLERANCE
            (args.out/"summary.json").write_text(json.dumps(report, indent=2))
            experiment.log_metrics({name+"/"+key:value for key,value in metrics.items()})
            experiment.log_asset(str(args.out/(name+".npz")))
            if name == "original" and not report["original_replay_pass"]:
                raise ValueError("Original AIC replay differs by more than .002; JPEG stress audit aborted")
        for name in ("summary.json", "comet.json", "split.json"):
            experiment.log_asset(str(args.out/name))
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
