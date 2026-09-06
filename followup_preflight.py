"""Actual V100 gate for control/late-detail Wavelet before matched training."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import socket
import time

import torch


def identical_outputs(left, right) -> bool:
    return len(left) == len(right) and all(
        torch.isfinite(a).all().item() and torch.isfinite(b).all().item()
        and torch.equal(a, b) for a, b in zip(left, right))


def identical_rng(left, right) -> bool:
    return len(left) == len(right) and all(torch.equal(a, b) for a, b in zip(left, right))


def initialize_from_donor(model, ema, checkpoint, *, detail_skip: bool):
    from aic.checkpoints import load_wavelet_fresh_init
    return load_wavelet_fresh_init(model, ema, checkpoint, wavelet_variant="detail",
                                   detail_skip=detail_skip)


def run_with_report(path: Path, run) -> None:
    """Reserve the report once, retaining ordinary preparation/runtime errors."""
    with path.open("x", encoding="utf-8") as stream:
        report = {"status": "running"}
        json.dump(report, stream)
        stream.flush()
        try:
            run(report)
            report["status"] = "completed"
        except Exception as exc:
            report["status"] = "failed"
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            stream.seek(0)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.truncate()


def postprocess_timing(probability, original_shape: tuple[int, int], repeats: int = 30) -> dict:
    """CPU baseline-mask cost, measured separately from preloaded GPU forward."""
    import cv2
    import numpy as np
    height, width = original_shape
    if repeats <= 0 or height <= 0 or width <= 0:
        raise ValueError("positive repeats and original dimensions are required")
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        mask = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR) >= .5
        # Include the area gate calculation used by normal mask assembly.
        if mask.mean() < 0.0:
            mask.fill(False)
        timings.append((time.perf_counter() - started) * 1000)
    return {"postprocess_ms": float(np.mean(timings)),
            "postprocess_p95_ms": float(np.percentile(timings, 95)),
            "postprocess_shape": [height, width],
            "postprocess_scope": "CPU resize/binarize/area, original size of one real sample; "
                "excludes decode, H2D/D2H, sigmoid and PNG; not end-to-end latency"}


def _run_preflight(root: Path, report: dict) -> None:
    import pandas as pd
    from torch.utils.data import default_collate
    from aic.data import DatasetConfig, ManipulationDataset, encoder_preprocessing
    from aic.engine import forward_batch, set_seed
    from aic.index import build_index, split_index
    from aic.model import ModelEma, build_model
    from aic.sources import make_source
    from followup_experiment import WORKSPACE, sha256, validate_gate, validate_matrix
    from native_preflight import cuda_batch, resources, training_step

    if not torch.cuda.is_available() or "V100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("preflight requires real Tesla V100")
    matrix = json.loads((root / "matrix.json").read_text(encoding="utf-8"))
    validate_matrix(matrix)
    donor = Path(matrix["donor_path"])
    if sha256(donor) != matrix["donor_sha256"]:
        raise ValueError("donor hash mismatch")
    torch.set_num_threads(8)
    set_seed(42)
    index_path = WORKSPACE / "work/meta/train_full.csv"
    train, val = split_index(build_index(index_path, use_src_negatives=True, seed=42),
                             val_ratio=.06, seed=42)
    if len(train) != 136778 or len(val) != 9451 or set(train.group) & set(val.group):
        raise ValueError("unexpected full split/group overlap")
    selected = pd.concat([train[train.kind == kind].sort_values("img_path").head(count)
        for kind, count in (("stage1_pos", 6), ("stage1_neg", 3), ("src_neg", 3))], ignore_index=True)
    prep = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")
    dataset = ManipulationDataset(selected, make_source(WORKSPACE / "data_native"),
        make_source(WORKSPACE / "data"), DatasetConfig(size=1024, train=True, soft_mask=True,
            aug_preset="mild_freq", seed=42, interpolation=prep["interpolation"]))
    if len(dataset) != 12:
        raise ValueError("real-data preflight requires twelve images")
    cpu_batch = default_collate([dataset[i] for i in range(12)])
    one = cuda_batch(cpu_batch, 1)
    report.update({"manifest_sha256": sha256(root / "code_manifest.sha256"),
              "index_sha256": sha256(index_path),
              "native_manifest_sha256": sha256(WORKSPACE / "data_native.manifest.json"),
              "native_health_sha256": sha256(WORKSPACE / "data_native.health.json"),
              "gpu": torch.cuda.get_device_name(0), "node": socket.gethostname(),
              "job_id": os.environ.get("SLURM_JOB_ID"), "n_train": len(train), "n_val": len(val),
              "arms": {}})
    checkpoint = torch.load(donor, map_location="cpu", weights_only=False)
    reference = None
    reference_rng = None
    try:
        for arm in ("control", "skip"):
            set_seed(42)
            print(f"PREFLIGHT START {arm}", flush=True)
            model = build_model(architecture="wavelet", encoder="tu-maxvit_tiny_tf_512.in1k",
                encoder_weights=None, decoder_channels=(128, 64, 32, 16, 8), native_size=1024,
                deep_supervision=True, detail_trainable=True, detail_skip=arm == "skip")
            ema = ModelEma(model)
            loaded = initialize_from_donor(model, ema, checkpoint, detail_skip=arm == "skip")
            current_rng = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone())
            outputs = []
            for network in (model, ema.module):
                network.cuda().to(memory_format=torch.channels_last).eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    outputs.append(tuple(t.detach().cpu() for t in forward_batch(network, one, "cuda", True)))
            if arm == "control":
                reference = outputs
                reference_rng = current_rng
            result = {"donor_sha256": matrix["donor_sha256"], "load_mode": loaded.mode,
                      "model_zero_step_equal": identical_outputs(reference[0], outputs[0]),
                      "ema_zero_step_equal": identical_outputs(reference[1], outputs[1]),
                      "rng_equal": identical_rng(reference_rng, current_rng)}
            report["arms"][arm] = result
            if not all(result[key] for key in ("model_zero_step_equal", "ema_zero_step_equal", "rng_equal")):
                raise ValueError("zero-init model/EMA/RNG parity failed")
            probability = torch.sigmoid(outputs[0][0][0, 0].float()).numpy()
            original_shape = (int(cpu_batch["orig_h"][0]), int(cpu_batch["orig_w"][0]))
            result.update(postprocess_timing(probability, original_shape))
            del ema, outputs
            result.update(resources(model, one))
            full = cuda_batch(cpu_batch)
            skip_before = model.detail_skip.weight.detach().clone() if arm == "skip" else None
            result.update(training_step(model, full, "wavelet"))
            if arm == "skip":
                weight = model.detail_skip.weight
                result["skip_updated"] = bool(weight.grad is not None
                    and torch.isfinite(weight.grad).all().item()
                    and weight.grad.abs().sum().item() > 0
                    and not torch.equal(skip_before, weight.detach()))
                result["skip_gradient_l1"] = float(weight.grad.abs().sum()) if weight.grad is not None else 0.
            result["passed"] = True
            validate_gate(report, arm, report["manifest_sha256"], matrix)
            print("PREFLIGHT RESULT " + arm + " " + json.dumps(result, allow_nan=False), flush=True)
            del model, full, skip_before
            gc.collect()
            torch.cuda.empty_cache()
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    print("PREFLIGHT ALL ARMS PASSED", flush=True)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=root / "followup_gates.json")
    args = parser.parse_args()
    run_with_report(args.output, lambda report: _run_preflight(root, report))


if __name__ == "__main__":
    main()
