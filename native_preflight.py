"""Bounded real-data checkpoint, resource and training-step gates on one V100."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate
from torch.utils.flop_counter import FlopCounterMode

from aic.checkpoints import load_wavelet_fresh_init
from aic.data import DatasetConfig, ManipulationDataset, encoder_preprocessing
from aic.engine import forward_batch, set_seed
from aic.index import build_index, split_index
from aic.losses import SegmentationLoss
from aic.model import ModelEma, build_model
from aic.train import _make_optimizer
from native_experiment import DONOR_SHA, WORKSPACE, donor_path, sha256, validate_gate


def new_model(arm):
    shared = dict(encoder="tu-maxvit_tiny_tf_512.in1k", encoder_weights=None,
                  decoder_channels=(128, 64, 32, 16, 8), deep_supervision=True)
    if arm == "wavelet":
        return build_model(architecture="wavelet", native_size=1024,
                           detail_trainable=True, **shared)
    return build_model(architecture="combined", img_size=576, decoder_attention=None,
                       forensic_input_size=1024 if arm == "forensic1024" else 576, **shared)


def cuda_batch(batch, count=None):
    result = {}
    for key in ("image", "forensic_image", "mask", "label"):
        if key in batch:
            value = batch[key] if count is None else batch[key][:count]
            value = value.to("cuda")
            result[key] = value.contiguous(memory_format=torch.channels_last) if value.ndim == 4 else value
    return result


def training_step(model, batch, arm):
    model.train()
    args = argparse.Namespace(lr=1.5e-5, encoder_lr_scale=1.0, detail_lr_scale=10.0,
                              weight_decay=.01)
    optimizer = _make_optimizer(model, args, "cuda")
    criterion = SegmentationLoss(bce_weight=1, dice_weight=1, cls_weight=.5,
        lovasz_weight=.5, aux_weight=.25, edge_weight=.2, positive_only_mask_loss=True,
        negative_area_weight=.1, negative_area_target=.005, boundary_radius=2)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    parameter = (next(iter(model.detail_parameters())) if arm == "wavelet"
                 else model.forensic.bayar.weight)
    original = parameter.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    for attempt in range(1, 9):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = forward_batch(model, batch, "cuda", channels_last=True)
            expected = 1024 if arm == "wavelet" else 576
            if outputs[0].shape != (12, 1, expected, expected):
                raise ValueError(f"wrong training mask shape: {outputs[0].shape}")
            loss, parts = criterion(*outputs[:2], batch["mask"], batch["label"],
                                    outputs[2], outputs[3])
        if not torch.isfinite(loss):
            raise ValueError("non-finite actual-data loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_l1 = float(parameter.grad.detach().abs().sum())
        finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        changed = int((parameter.detach() != original).sum())
        if finite and grad_l1 > 0 and changed > 0:
            return {"finite_step": True, "loss": parts, "gradient_l1": grad_l1,
                    "updated_parameter_elements": changed, "attempts": attempt,
                    "batch_size": 12, "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "mask_shape": list(outputs[0].shape)}
        if finite:
            raise ValueError("finite backward produced no forensic/detail update")
    raise ValueError("exhausted eight bounded AMP scaler attempts")


def resources(model, batch):
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        forward_batch(model, batch, "cuda", True)
    gflops = counter.get_total_flops() / 1e9
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(10):
            forward_batch(model, batch, "cuda", True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(30):
            forward_batch(model, batch, "cuda", True)
        torch.cuda.synchronize()
    return {"gflops": gflops, "fp16_ms": (time.perf_counter() - started) * 1000 / 30,
            "latency_scope": "batch1 preloaded GPU inputs, fp16 autocast forward; excludes decode/resize/H2D"}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=root / "resource_gates.json")
    args = parser.parse_args()
    if not torch.cuda.is_available() or "V100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("resource gate requires a real Tesla V100")
    set_seed(42)
    torch.set_num_threads(8)
    index_path = WORKSPACE / "work/meta/train_full.csv"
    index = build_index(index_path, use_src_negatives=True, seed=42)
    train, val = split_index(index, val_ratio=.06, seed=42)
    if len(train) != 136778 or len(val) != 9451 or set(train.group) & set(val.group):
        raise ValueError("unexpected full-pool split or group leakage")
    selected = pd.concat([train[train.kind == kind].sort_values("img_path").head(count)
                          for kind, count in (("stage1_pos", 6), ("stage1_neg", 3), ("src_neg", 3))],
                         ignore_index=True)
    if len(selected) != 12:
        raise ValueError("preflight requires real positive/official/src-negative samples")
    from aic.sources import make_source
    images, masks = make_source(WORKSPACE / "data_native"), make_source(WORKSPACE / "data")
    prep = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")
    batches = {}
    for arm in ("forensic576", "forensic1024", "wavelet"):
        cfg = DatasetConfig(size=1024 if arm == "wavelet" else 576,
            forensic_size=None if arm == "wavelet" else (1024 if arm == "forensic1024" else 576),
            augmentation_size=1024, train=True, soft_mask=True, aug_preset="mild_freq",
            seed=42, interpolation=prep["interpolation"])
        dataset = ManipulationDataset(selected, images, masks, cfg)
        batches[arm] = default_collate([dataset[i] for i in range(12)])
    for key in ("image", "mask", "label"):
        if not torch.equal(batches["forensic576"][key], batches["forensic1024"][key]):
            raise ValueError(f"causal A/B mismatch: {key}")
    if not torch.equal(batches["forensic1024"]["forensic_image"], batches["wavelet"]["image"]):
        raise ValueError("native forensic and wavelet source-view mismatch")
    report = {"manifest_sha256": sha256(root / "code_manifest.sha256"),
              "index_sha256": sha256(index_path), "node": socket.gethostname(),
              "native_manifest_sha256": sha256(WORKSPACE / "data_native.manifest.json"),
              "native_health_sha256": sha256(WORKSPACE / "data_native.health.json"),
              "job_id": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(0),
              "n_train": len(train), "n_val": len(val), "arms": {}}
    failures = []
    for arm in ("forensic576", "forensic1024", "wavelet"):
        set_seed(42)
        print(f"PREFLIGHT START {arm}", flush=True)
        actual_sha = sha256(donor_path(arm))
        if actual_sha != DONOR_SHA[arm]:
            raise ValueError(f"donor hash mismatch: {arm}")
        checkpoint = torch.load(donor_path(arm), map_location="cpu", weights_only=False)
        model = new_model(arm)
        if arm == "wavelet":
            ema = ModelEma(model)
            loaded = load_wavelet_fresh_init(model, ema, checkpoint, wavelet_variant="detail")
            if loaded.mode != "exact-v4":
                raise ValueError("wavelet continuation must use exact v4 donor loading")
            del ema
        else:
            if checkpoint.get("architecture_version") != 3:
                raise ValueError("expected immutable combined v3 donor")
            model.load_state_dict(checkpoint["model"], strict=True)
            off_channel = model.forensic.srm.clone()
            off_channel[model.forensic._srm_order, model.forensic._srm_channels] = 0
            if torch.count_nonzero(off_channel) != 0:
                raise ValueError("donor SRM is not compatible with exact grouped computation")
        del checkpoint
        model = model.cuda().to(memory_format=torch.channels_last)
        one = cuda_batch(batches[arm], 1)
        result = {"donor_sha256": actual_sha, "paired_inputs_equal": True}
        result.update(resources(model, one))
        del one
        full = cuda_batch(batches[arm])
        result.update(training_step(model, full, arm))
        result["passed"] = True
        report["arms"][arm] = result
        try:
            validate_gate(report, arm, report["manifest_sha256"])
        except ValueError as exc:
            result["passed"] = False
            result["gate_error"] = str(exc)
            failures.append(str(exc))
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
        print("PREFLIGHT RESULT " + arm + " " + json.dumps(result, allow_nan=False), flush=True)
        del model, full
        gc.collect()
        torch.cuda.empty_cache()
    if failures:
        raise RuntimeError("; ".join(failures))
    print("PREFLIGHT ALL ARMS PASSED", flush=True)


if __name__ == "__main__":
    main()
