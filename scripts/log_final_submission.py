"""Attach a validated final ZIP to its existing training Comet run.

Credentials are inherited from the approved launcher; .env is never read here.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.engine import expert_mask_thresholds
from aic.model import mean_experts_enabled
from aic import roi
from aic.roi import roi_enabled, validate_roi_bundle


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def log_submission(run_dir, submission, validation):
    run_dir, submission, validation = Path(run_dir), Path(submission), Path(validation)
    verified = json.loads(validation.read_text())
    flags = ("coverage_and_order_verified", "png_mode_and_binary_verified", "native_sizes_verified")
    if not all(verified.get(flag) is True for flag in flags):
        raise ValueError("submission requires verified coverage/order, L binary PNGs and native sizes")
    if not isinstance(verified.get("rows"), int) or verified["rows"] <= 0 or verified.get("png_masks") != verified["rows"]:
        raise ValueError("validation must confirm a positive equal row/mask count")
    if Path(verified.get("submission", "")).resolve() != submission.resolve():
        raise ValueError("validation describes a different submission path")
    submission_hash = sha256(submission)
    if verified.get("submission_sha256") != submission_hash:
        raise ValueError("submission changed since validation")
    comet = json.loads((run_dir / "comet.json").read_text())
    if not isinstance(comet.get("key"), str) or not comet["key"]:
        raise ValueError("run-dir/comet.json requires the existing training experiment key")
    checkpoint_path = run_dir / "best.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    best, saved = checkpoint["best"], checkpoint["args"]
    keep_small_masks = saved.get("keep_small_masks", False)
    if type(keep_small_masks) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    mean_experts = mean_experts_enabled(saved, best)
    roi_coarse = validate_roi_bundle(checkpoint)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, check=False)
    metadata = {"checkpoint_sha256": sha256(checkpoint_path), "submission_sha256": submission_hash,
                "validation_sha256": sha256(validation), "rows": verified["rows"], "batch_size": 1,
                "epoch": checkpoint["epoch"], "validation_aic": best["aic"],
                "threshold": best["threshold"], "cls_threshold": best["cls_threshold"], "min_area": best["min_area"],
                "weight_source": "ema" if checkpoint.get("ema") else "model", "encoder": saved["encoder"],
                "decoder": saved["decoder"], "size": saved["size"], "num_experts": saved.get("num_experts", 1),
                "amp_dtype": checkpoint.get("amp_dtype"), "channels_last": saved.get("channels_last", False),
                "encoder_normalization": saved.get("encoder_normalization", False),
                "forensic_fusion": saved.get("forensic_fusion", False),
                "decoder_channels": list(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
                "code_commit": git.stdout.strip() if git.returncode == 0 else None,
                **{flag: verified[flag] for flag in flags}}
    thresholds = expert_mask_thresholds(best, saved.get("num_experts", 1))
    if thresholds is not None:
        metadata.update(threshold_expert0=thresholds[0], threshold_expert1=thresholds[1])
    if keep_small_masks:
        metadata["keep_small_masks"] = True
    if mean_experts:
        metadata["mean_experts"] = True
    if roi_enabled(saved):
        metadata["roi_policy"] = dict(saved["roi_policy"])
    if roi_coarse is not None:
        metadata.update(roi_coarse_source_sha256=roi_coarse["source_checkpoint_sha256"],
            roi_coarse_epoch_anchor=roi_coarse["epoch_anchor"], roi_global_class_source="A448",
            roi_model_gflops_passes=list(roi.DUAL_ROI_GFLOPS_PASSES),
            roi_model_gflops_sum=sum(roi.DUAL_ROI_GFLOPS_PASSES))
    from comet_ml import ExistingExperiment
    experiment = ExistingExperiment(previous_experiment=comet["key"], log_code=False,
                                    log_env_details=False, log_env_host=False, log_env_gpu=False, log_env_cpu=False,
                                    log_git_metadata=False, log_git_patch=False, auto_metric_logging=False,
                                    auto_param_logging=False, auto_output_logging=False)
    try:
        experiment.log_parameters({f"submission/{submission.stem}/{name}": value for name, value in metadata.items()})
        experiment.log_asset(str(submission))
        experiment.log_asset(str(validation))
        metadata["comet_url"] = experiment.url
    finally:
        experiment.end()
    Path(str(submission) + ".comet.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(json.dumps(log_submission(args.run_dir, args.submission, args.validation), indent=2))


if __name__ == "__main__":
    main()
