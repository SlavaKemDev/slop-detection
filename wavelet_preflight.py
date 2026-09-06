"""Fail-closed cluster preflight for the production wavelet training path."""

from __future__ import annotations

import argparse
import gc
import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from aic.data import DatasetConfig, ManipulationDataset, encoder_preprocessing
from aic.index import build_index, filter_train_groups, split_index
from aic.losses import SegmentationLoss
from aic.model import build_model
from aic.preflight import run_bounded_detail_attempts
from aic.sources import make_source
from aic.train import _make_optimizer
from aic.wavelet import (
    adapt_combined_state,
    assert_complete_adaptation,
    compact_adaptation_report,
    haar_pack,
)
from wavelet_train_job import (
    DONOR,
    NATIVE_SOURCE,
    WORKSPACE,
    learning_rate_matches,
)


MAX_DETAIL_STEP_ATTEMPTS = 8


def _new_model(detail_trainable: bool) -> torch.nn.Module:
    return build_model(
        architecture="wavelet",
        encoder="tu-maxvit_tiny_tf_512.in1k",
        encoder_weights=None,
        decoder_channels=(128, 64, 32, 16, 8),
        native_size=1024,
        deep_supervision=True,
        detail_trainable=detail_trainable,
    )


def _adapt(model: torch.nn.Module, donor: dict[str, torch.Tensor]) -> dict:
    report = adapt_combined_state(model, donor)
    assert_complete_adaptation(model, report)
    return compact_adaptation_report(report)


def _optimizer_args() -> Namespace:
    return Namespace(
        lr=1.5e-5,
        encoder_lr_scale=1.0,
        detail_lr_scale=10.0,
        weight_decay=1e-2,
    )


def _criterion() -> SegmentationLoss:
    return SegmentationLoss(
        bce_weight=1.0,
        dice_weight=1.0,
        cls_weight=0.5,
        use_focal=False,
        lovasz_weight=0.5,
        aux_weight=0.25,
        edge_weight=0.2,
        positive_only_mask_loss=True,
        negative_area_weight=0.1,
        negative_area_target=0.005,
        boundary_radius=2,
    )


def _one_step(
    model: torch.nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
    *,
    expect_detail_update: bool,
) -> dict:
    model = model.cuda().to(memory_format=torch.channels_last).train()
    images = images.cuda().to(memory_format=torch.channels_last)
    masks = masks.cuda()
    labels = labels.cuda()
    optimizer_args = _optimizer_args()
    optimizer = _make_optimizer(model, optimizer_args, "cuda")
    scaler = torch.amp.GradScaler("cuda")
    group_lrs = {group["name"]: group["lr"] for group in optimizer.param_groups}
    detail = model.detail_parameters()[0]

    def run_attempt() -> dict:
        before = detail.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            mask_logits, cls_logits, aux_logits, edge_logits = model(images)
            loss, parts = _criterion()(
                mask_logits, cls_logits, masks, labels, aux_logits, edge_logits
            )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite loss: {float(loss)}")
        scale_before = float(scaler.get_scale())
        scaler.scale(loss).backward()
        scaled_gradient_l1 = (0.0 if detail.grad is None else
                              float(detail.grad.detach().abs().sum().float().cpu()))
        scaler.unscale_(optimizer)
        gradient_l1 = (0.0 if detail.grad is None else
                       float(detail.grad.detach().abs().sum().float().cpu()))
        detail_gradient_finite = bool(
            detail.grad is not None and torch.isfinite(detail.grad).all()
        )
        nonfinite_gradient_tensors = sum(
            not bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
            if parameter.grad is not None
        )
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
        changed_l1 = float((detail.detach() - before).abs().sum().float().cpu())
        result = {
            "loss": float(loss.detach().float().cpu()),
            "loss_parts": parts,
            "detail_gradient_l1": gradient_l1,
            "detail_gradient_l1_scaled": scaled_gradient_l1,
            "detail_gradient_finite": detail_gradient_finite,
            "nonfinite_gradient_tensors": nonfinite_gradient_tensors,
            "scale_before": scale_before,
            "scale_after": scale_after,
            "optimizer_step_skipped": scale_after < scale_before,
            "detail_update_l1": changed_l1,
            "mask_shape": list(mask_logits.shape),
            "edge_shape": list(edge_logits.shape),
            "aux_shapes": [list(item.shape) for item in aux_logits],
        }
        print("optimizer step diagnostics: " + json.dumps(result, sort_keys=True),
              flush=True)
        return result

    detail_result = (
        run_bounded_detail_attempts(
            run_attempt, max_attempts=MAX_DETAIL_STEP_ATTEMPTS
        )
                     if expect_detail_update else run_attempt())
    gradient_l1 = detail_result["detail_gradient_l1"]
    changed_l1 = detail_result["detail_update_l1"]
    if expect_detail_update:
        expected_detail_lr = optimizer_args.lr * optimizer_args.detail_lr_scale
        if not learning_rate_matches(group_lrs.get("detail"), expected_detail_lr):
            raise RuntimeError(f"wrong detail LR group: {group_lrs}")
    else:
        if "detail" in group_lrs or gradient_l1 != 0 or changed_l1 != 0:
            raise RuntimeError("LL-only detail tensor changed")
    return {
        "loss": detail_result["loss"],
        "loss_parts": detail_result["loss_parts"],
        "group_lrs": group_lrs,
        "detail_gradient_l1": gradient_l1,
        "detail_gradient_l1_scaled": detail_result["detail_gradient_l1_scaled"],
        "detail_gradient_finite": detail_result["detail_gradient_finite"],
        "nonfinite_gradient_tensors": detail_result["nonfinite_gradient_tensors"],
        "scale_before": detail_result["scale_before"],
        "scale_after": detail_result["scale_after"],
        "optimizer_step_skipped": detail_result["optimizer_step_skipped"],
        "detail_step_attempts": detail_result.get("attempts", 1),
        "detail_step_retries": detail_result.get("retries", 0),
        "detail_step_history": detail_result.get("attempt_history", [detail_result]),
        "detail_update_l1": changed_l1,
        "mask_shape": detail_result["mask_shape"],
        "edge_shape": detail_result["edge_shape"],
        "aux_shapes": detail_result["aux_shapes"],
    }


@torch.no_grad()
def _resource_probe(model: torch.nn.Module, iterations: int) -> dict:
    model = model.cuda().eval()
    image = torch.randn(1, 3, 1024, 1024, device="cuda")
    with FlopCounterMode(display=False) as counter:
        mask_logits, _ = model(image)
    gflops = counter.get_total_flops() / 1e9
    if mask_logits.shape != (1, 1, 1024, 1024) or gflops > 100:
        raise RuntimeError(f"resource/shape gate failed: {gflops}, {mask_logits.shape}")
    model = model.half()
    image = image.half()
    for _ in range(5):
        model(image)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        model(image)
    torch.cuda.synchronize()
    latency = (time.perf_counter() - started) * 1000 / iterations
    if latency > 50:
        raise RuntimeError(f"latency gate failed: {latency:.3f} ms")
    return {"strict_gflops": gflops, "latency_ms_fp16_batch1": latency}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latency-iters", type=int, default=10)
    args = parser.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)

    index = build_index(
        f"{WORKSPACE}/work/meta/train_full.csv",
        use_src_negatives=True,
        seed=42,
    )
    train_index, val_index = split_index(index, 0.06, 42)
    groups = Path(f"{WORKSPACE}/work/native_ab_half/train_groups.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    train_index = filter_train_groups(train_index, groups)
    if len(train_index) != 68_597 or len(val_index) != 9_451:
        raise RuntimeError(f"split drift: train={len(train_index)}, val={len(val_index)}")

    preprocessing = encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")
    source = make_source(NATIVE_SOURCE)
    masks_source = make_source(f"{WORKSPACE}/data")
    dataset = ManipulationDataset(
        train_index,
        source,
        masks_source,
        DatasetConfig(
            size=1024,
            train=True,
            aug_preset="mild_freq",
            seed=42,
            interpolation=preprocessing["interpolation"],
            soft_mask=True,
        ),
    )
    positive_index = int(np.flatnonzero(train_index["label"].to_numpy() > 0.5)[0])
    negative_index = int(np.flatnonzero(train_index["label"].to_numpy() < 0.5)[0])
    batch = [dataset[positive_index], dataset[negative_index]]
    images = torch.stack([item["image"] for item in batch])
    masks = torch.stack([item["mask"] for item in batch])
    labels = torch.stack([item["label"] for item in batch])
    if float(images.min()) < 0 or float(images.max()) > 1:
        raise RuntimeError("dataset did not return raw [0,1] RGB")
    packed = haar_pack(images)
    detail = packed[:, 3:]

    checkpoint = torch.load(DONOR, map_location="cpu", weights_only=False)
    donor = checkpoint.get("ema") or checkpoint.get("model")
    if not isinstance(donor, dict):
        raise TypeError("donor checkpoint has no state dict")

    detail_model = _new_model(detail_trainable=True)
    detail_adaptation = _adapt(detail_model, donor)
    detail_result = _one_step(
        detail_model, images, masks, labels, expect_detail_update=True
    )
    del detail_model
    gc.collect()
    torch.cuda.empty_cache()

    ll_model = _new_model(detail_trainable=False)
    ll_adaptation = _adapt(ll_model, donor)
    ll_result = _one_step(ll_model, images, masks, labels, expect_detail_update=False)
    resource = _resource_probe(ll_model, args.latency_iters)

    result = {
        "status": "ok",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "split": {"train": len(train_index), "val": len(val_index)},
        "dataset": {
            "interpolation": int(preprocessing["interpolation"]),
            "image_min": float(images.min()),
            "image_max": float(images.max()),
            "detail_mean": detail.mean(dim=(0, 2, 3)).tolist(),
            "detail_std": detail.std(dim=(0, 2, 3)).tolist(),
        },
        "detail_adaptation": detail_adaptation,
        "ll_only_adaptation": ll_adaptation,
        "detail_step": detail_result,
        "ll_only_step": ll_result,
        **resource,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
