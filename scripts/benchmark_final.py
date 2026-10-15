"""Measure batch-1 final inference on at most 16 fixed stage2 validation RGBs.

No data/weights downloads. Normal CLI runs log to Comet using inherited server
credentials; the synthetic unit smoke calls benchmark() without a connection.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.data import TestDataset
from aic.engine import expert_mask_thresholds, suppressed_by_gates
from aic.flops_check import LIMIT_GFLOPS, LIMIT_MS, strict_gflops
from aic.model import build_model, mean_experts_enabled
from aic.roi import (ROI_POLICY, infer_native_roi, infer_native_roi_pair, load_roi_coarse,
                     roi_enabled, validate_roi_bundle)
from aic.sources import make_source


class SelectedExpert(torch.nn.Module):
    """Let the existing FLOPs counter exercise every stored decoder separately."""
    def __init__(self, model, expert):
        super().__init__()
        self.model, self.expert = model, expert

    def forward(self, images):
        routes = torch.full((len(images),), self.expert, device=images.device, dtype=torch.long)
        return self.model(images, expert_index=routes)


@torch.no_grad()
def benchmark(args, checkpoint):
    saved = checkpoint["args"]
    keep_small_masks = saved.get("keep_small_masks", False)
    if type(keep_small_masks) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    best = checkpoint.get("best", {})
    mean_experts = mean_experts_enabled(saved, best)
    roi_coarse = validate_roi_bundle(checkpoint)
    use_roi = roi_enabled(saved)
    expert_thresholds = expert_mask_thresholds(best, saved.get("num_experts", 1))
    manifest_path = Path(args.index)
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if checkpoint.get("manifest_sha256") != manifest_hash:
        raise ValueError("benchmark requires the checkpoint's exact fixed training manifest")
    table = pd.read_csv(manifest_path, keep_default_na=False)
    required = {"img_path", "stage", "split", "label", "group"}
    if not required.issubset(table.columns) or table.groupby("group")["split"].nunique().max() > 1:
        raise ValueError("invalid fixed training manifest or leaking groups")
    held_out = table[table["stage"].eq("stage2") & table["split"].eq("val")]
    selected = []
    for label in (1, 0):
        pool = held_out[held_out["label"].eq(label)].drop_duplicates("img_path")
        if pool.empty:
            raise ValueError("stage2 validation must contain edited and clean RGB images")
        selected.append(pool.sample(min(8, len(pool)), random_state=42))
    selected = pd.concat(selected).reset_index(drop=True)
    assert 2 <= len(selected) <= 16

    device = args.device
    model = build_model(encoder=saved["encoder"], decoder=saved["decoder"],
                        encoder_weights=None, use_forensic_stem=not saved["no_forensic_stem"],
                        num_experts=saved.get("num_experts", 1),
                        encoder_normalization=saved.get("encoder_normalization", False),
                        forensic_fusion=saved.get("forensic_fusion", False),
                        decoder_channels=tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
                        img_size=saved["size"] if saved.get("forensic_fusion", False) else None,
                        **({"mean_experts": True} if mean_experts else {}))
    use_ema = bool(checkpoint.get("ema"))
    model.load_state_dict(checkpoint["ema"] if use_ema else checkpoint["model"])
    model = model.to(device).eval()
    channels_last = saved.get("channels_last", False)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    amp_dtype = torch.bfloat16 if checkpoint.get("amp_dtype") == "bfloat16" else torch.float16
    coarse_model = load_roi_coarse(roi_coarse, device) if roi_coarse is not None else None
    if use_roi:
        roi_gflops = ([strict_gflops(coarse_model, 448, device), strict_gflops(model, 384, device)]
            if coarse_model is not None else
            [strict_gflops(model, ROI_POLICY[key], device) for key in ("coarse_size", "fine_size")])
        gflops = [sum(roi_gflops)]
    elif mean_experts:
        gflops = [strict_gflops(model, saved["size"], device)]
    else:
        gflops = [strict_gflops(SelectedExpert(model, expert) if model.num_experts > 1 else model,
                               saved["size"], device) for expert in range(model.num_experts)]
    assert max(gflops) <= LIMIT_GFLOPS, f"selected branch exceeds 100 GFLOPs: {gflops}"

    threshold, cls_threshold, min_area = (best.get("threshold", .5),
                                         best.get("cls_threshold", 0.), best.get("min_area", 0.))
    source = make_source(args.data)
    dataset = None if use_roi else TestDataset(selected["img_path"].tolist(), source, size=saved["size"])

    def synchronize():
        if device == "cuda":
            torch.cuda.synchronize()

    def infer(index, png_path):
        synchronize()
        marks = [time.perf_counter()]
        if use_roi:
            original = np.asarray(Image.open(io.BytesIO(source.read(selected.iloc[index]["img_path"]))).convert("RGB"))
            h, w = original.shape[:2]
            marks.append(time.perf_counter())
            probability, cls_probability = (infer_native_roi_pair(coarse_model, model, original, device, amp_dtype, channels_last)
                if coarse_model is not None else infer_native_roi(model, original, device, amp_dtype, channels_last))
            synchronize()
            marks.append(time.perf_counter())
            mask_threshold = threshold
            names = ("read", "roi_inference", "postprocess", "png_save")
        else:
            sample = dataset[index]
            images = sample["image"].unsqueeze(0)
            if device == "cuda":
                images = images.pin_memory()
            marks.append(time.perf_counter())
            images = images.to(device, non_blocking=True)
            if channels_last:
                images = images.to(memory_format=torch.channels_last)
            synchronize()
            marks.append(time.perf_counter())
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
                if expert_thresholds is None:
                    mask_logits, cls_logits = model(images)
                else:
                    mask_logits, cls_logits, router_logits = model(images, return_router=True)
            synchronize()
            marks.append(time.perf_counter())
            probabilities = torch.sigmoid(mask_logits.float()).cpu().numpy()[0, 0]
            cls_probability = torch.sigmoid(cls_logits.float().flatten()).cpu().numpy()[0]
            synchronize()
            marks.append(time.perf_counter())
            h, w = sample["orig_h"], sample["orig_w"]
            probability = cv2.resize(probabilities, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_threshold = threshold if expert_thresholds is None else expert_thresholds[int(router_logits.argmax(1).item())]
            names = ("read_preprocess", "h2d", "forward", "d2h", "postprocess", "png_save")
        mask = probability >= mask_threshold
        if suppressed_by_gates(cls_probability, mask.mean(), cls_threshold, min_area, keep_small_masks):
            mask = np.zeros_like(mask)
        mask = mask.astype(np.uint8) * 255
        marks.append(time.perf_counter())
        Image.fromarray(mask).save(png_path, compress_level=1)
        marks.append(time.perf_counter())
        # Verification is outside measured inference, as in submission checks.
        with Image.open(png_path) as png:
            output = np.asarray(png)
            assert png.mode == "L" and output.shape == (h, w)
            assert set(np.unique(output)).issubset({0, 255})
        durations = {name: 1000 * (end - start) for name, start, end in zip(names, marks, marks[1:])}
        durations["full"] = 1000 * (marks[-1] - marks[0])
        return {"img_path": selected.iloc[index]["img_path"], "label": int(selected.iloc[index]["label"]),
                "height": h, "width": w, "predicted_area": float((output > 0).mean()), "ms": durations}

    with tempfile.TemporaryDirectory(prefix="aic-final-benchmark-") as directory:
        directory = Path(directory)
        for _ in range(3):
            infer(0, directory / "warmup.png")
        samples = [infer(i, directory / f"sample_{i}.png") for i in range(len(selected))]
    latency = {name: {"p50_ms": float(np.percentile([r["ms"][name] for r in samples], 50)),
                      "p95_ms": float(np.percentile([r["ms"][name] for r in samples], 95)),
                      "max_ms": float(max(r["ms"][name] for r in samples))}
               for name in samples[0]["ms"]}
    gpu_name, gpu_memory = None, None
    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        gpu_name, gpu_memory = properties.name, properties.total_memory / 1024**3
    target_hardware = bool(gpu_name and "H100" in gpu_name.upper() and "MIG" not in gpu_name.upper()
                           and 75 <= gpu_memory <= 85)
    cpu_name = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu_name = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), cpu_name)
    try:
        ram_gib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3
    except (ValueError, OSError):
        ram_gib = None
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()), "manifest": str(manifest_path.resolve()),
        "manifest_sha256": manifest_hash, "batch_size": 1, "warmups": 3, "samples_count": len(samples),
        "model": {"encoder": saved["encoder"], "decoder": saved["decoder"], "size": saved["size"],
                  "num_experts": model.num_experts, "use_ema": use_ema, "channels_last": channels_last,
                  "encoder_normalization": saved.get("encoder_normalization", False),
                  "forensic_fusion": saved.get("forensic_fusion", False),
                  "decoder_channels": list(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
                  "autocast_dtype": str(amp_dtype) if device == "cuda" else None,
                  "threshold": threshold, "cls_threshold": cls_threshold, "min_area": min_area},
        "hardware": {"device": device, "gpu": gpu_name, "gpu_memory_gib": gpu_memory,
                     "cpu": cpu_name, "ram_gib": ram_gib, "platform": platform.platform(),
                     "h100_80gb": target_hardware},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                     "numpy": np.__version__, "opencv": cv2.__version__,
                     "pillow": version("pillow"), "segmentation_models_pytorch": version("segmentation-models-pytorch")},
        "strict_gflops_by_expert": gflops, "strict_gflops_max": max(gflops), "latency": latency,
        "calibration": {"strict_gflops_le100": max(gflops) <= LIMIT_GFLOPS,
                        "h100_80gb_full_p95_le50ms": latency["full"]["p95_ms"] <= LIMIT_MS if target_hardware else None,
                        "h100_80gb_full_max_le50ms": latency["full"]["max_ms"] <= LIMIT_MS if target_hardware else None},
        "measurement": "Stage2 held-out RGB only; warm local file cache; CUDA synchronization at phase boundaries included. PNG verification excluded. Sampled calibration does not guarantee every input's deadline.",
        "samples": samples,
    }
    if expert_thresholds is not None:
        report["model"].update(threshold_expert0=expert_thresholds[0], threshold_expert1=expert_thresholds[1])
    if keep_small_masks:
        report["model"]["keep_small_masks"] = True
    if mean_experts:
        report["model"]["mean_experts"] = True
    if use_roi:
        report["model"]["roi_policy"] = dict(saved["roi_policy"])
        report["strict_gflops_roi_passes"] = roi_gflops
        if coarse_model is not None:
            report["model"]["roi_coarse_source_sha256"] = roi_coarse["source_checkpoint_sha256"]
            report["measurement"] += " Joint ROI includes A448+B384, selection, preprocessing and transfers; global class is A."
        else:
            report["measurement"] += " ROI inference includes both448/640 forwards, selection, preprocessing and transfers."
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", default="artifacts/benchmark_final.json")
    args = parser.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("inherit COMET_API_KEY and COMET_WORKSPACE from the approved server launcher")
    from comet_ml import Experiment
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    experiment = Experiment(project_name=checkpoint["args"].get("comet_project") or "aiijc26-slava-stage2-eda-moe",
                            workspace=os.environ["COMET_WORKSPACE"], auto_metric_logging=False,
                            auto_param_logging=False, auto_output_logging=False, log_code=False,
                            log_env_details=False, log_env_host=False,
                            log_env_gpu=False, log_env_cpu=False,
                            log_git_metadata=False, log_git_patch=False)
    experiment.set_name("hardwarebenchmark")
    try:
        report = benchmark(args, checkpoint)
        experiment.log_parameters({**report["model"], **report["hardware"], **report["versions"],
                                   "manifest_sha256": report["manifest_sha256"], "samples_count": report["samples_count"]})
        experiment.log_metrics({f"{phase}_{name}": value for phase, summary in report["latency"].items()
                                for name, value in summary.items()})
        experiment.log_metric("strict_gflops_max", report["strict_gflops_max"])
        experiment.log_asset(args.out)
        print(json.dumps({"report": str(Path(args.out).resolve()), "comet": experiment.url,
                          "hardware": report["hardware"], "calibration": report["calibration"],
                          "full": report["latency"]["full"], "forward": report["latency"].get("forward"),
                          "roi_inference": report["latency"].get("roi_inference")}, indent=2))
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
