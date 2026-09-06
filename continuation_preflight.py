"""Real-data EMA, resource, and finite-step gates run inside each allocation."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import socket
from collections.abc import Mapping

import torch
from continuation_experiment import (
    DONORS,
    WORKSPACE,
    prepare_selected_ema_checkpoint,
    sha256,
)
from followup_preflight import run_with_report


def state_dicts_equal(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor]) -> bool:
    if set(left) != set(right):
        return False
    return all(
        torch.isfinite(left[key]).all().item()
        and torch.isfinite(right[key]).all().item()
        and torch.equal(left[key], right[key])
        for key in left
    )


def _real_batch(arm: str):
    import pandas as pd
    from torch.utils.data import default_collate
    from aic.data import DatasetConfig, ManipulationDataset, encoder_preprocessing
    from aic.index import build_index, split_index
    from aic.sources import make_source

    workspace = Path(WORKSPACE)
    index_path = workspace / "work/meta/train_full.csv"
    index = build_index(index_path, use_src_negatives=True, seed=42)
    train, val = split_index(index, val_ratio=.06, seed=42)
    counts = val.kind.value_counts().to_dict()
    if len(train) != 136778 or len(val) != 9451 or set(train.group) & set(val.group):
        raise ValueError("unexpected full-pool split or group leakage")
    if counts != {"stage1_pos": 6158, "src_neg": 2498, "stage1_neg": 795}:
        raise ValueError(f"unexpected validation protocol counts: {counts}")
    selected = pd.concat([
        train[train.kind == kind].sort_values("img_path").head(count)
        for kind, count in (("stage1_pos", 6), ("stage1_neg", 3), ("src_neg", 3))
    ], ignore_index=True)
    if len(selected) != 12:
        raise ValueError("preflight requires twelve real positive/official/source samples")
    wavelet = arm == "wavelet"
    config = DatasetConfig(
        size=1024 if wavelet else 576,
        forensic_size=None if wavelet else 576,
        augmentation_size=1024,
        train=True,
        soft_mask=True,
        aug_preset="mild_freq",
        seed=42,
        interpolation=encoder_preprocessing("tu-maxvit_tiny_tf_512.in1k")["interpolation"],
    )
    dataset = ManipulationDataset(
        selected,
        make_source(workspace / "data_native"),
        make_source(workspace / "data"),
        config,
    )
    batch = default_collate([dataset[index] for index in range(12)])
    input_finite = all(
        torch.isfinite(batch[key]).all().item()
        for key in ("image", "mask", "label")
    )
    if "forensic_image" in batch:
        input_finite = input_finite and torch.isfinite(batch["forensic_image"]).all().item()
    if not input_finite:
        raise ValueError("real-data preflight batch contains non-finite values")
    if arm == "combined":
        paired_inputs_equal = (
            batch["image"].shape == batch["forensic_image"].shape
            and torch.equal(batch["image"], batch["forensic_image"])
        )
    else:
        paired_inputs_equal = "forensic_image" not in batch and batch["image"].shape[-2:] == (1024, 1024)
    if not paired_inputs_equal:
        raise ValueError("real-data paired input contract failed")
    provenance = {
        "index_sha256": sha256(index_path),
        "native_manifest_sha256": sha256(workspace / "data_native.manifest.json"),
        "native_health_sha256": sha256(workspace / "data_native.health.json"),
        "n_train": len(train),
        "n_val": len(val),
        "n_val_official": 6953,
        "n_val_source_negative": 2498,
    }
    return batch, paired_inputs_equal, input_finite, provenance


def _load_model_pair(arm: str, checkpoint: Mapping):
    from aic.checkpoints import load_wavelet_fresh_init
    from aic.model import ModelEma
    from native_preflight import new_model

    model_arm = "wavelet" if arm == "wavelet" else "forensic576"
    model = new_model(model_arm)
    ema = ModelEma(model)
    if arm == "wavelet":
        loaded = load_wavelet_fresh_init(model, ema, checkpoint, wavelet_variant="detail")
        if loaded.mode != "exact-v4":
            raise ValueError(f"wavelet continuation requires exact-v4 init, got {loaded.mode}")
    else:
        if checkpoint.get("architecture_version") != 3:
            raise ValueError("combined continuation requires architecture version 3")
        model.load_state_dict(checkpoint["model"], strict=True)
        ema.module.load_state_dict(checkpoint["ema"], strict=True)
    return model, ema


def _run_preflight(root: Path, arm: str, output: Path, derived_init: Path, report: dict) -> None:
    from aic.engine import forward_batch, set_seed
    from followup_preflight import identical_outputs, postprocess_timing
    from native_preflight import cuda_batch, resources, training_step

    if not torch.cuda.is_available() or "V100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("resource gate requires a real Tesla V100")
    donor = DONORS[arm]
    donor_path = Path(donor["path"])
    init_record = prepare_selected_ema_checkpoint(
        donor_path,
        derived_init,
        expected_sha=donor["sha256"],
        expected_epoch=donor["epoch"],
        expected_architecture=donor["architecture"],
        expected_architecture_version=donor["architecture_version"],
        allow_legacy_combined_metadata=arm == "combined",
    )
    original = torch.load(donor_path, map_location="cpu", weights_only=False)
    selected_ema = original["ema"]
    checkpoint = torch.load(derived_init, map_location="cpu", weights_only=False)
    model, ema = _load_model_pair(arm, checkpoint)
    model_equal = state_dicts_equal(model.state_dict(), selected_ema)
    ema_equal = state_dicts_equal(ema.module.state_dict(), selected_ema)
    if not model_equal or not ema_equal:
        raise ValueError("derived zero-step states do not equal selected donor EMA")

    set_seed(42)
    torch.set_num_threads(8)
    batch, paired_inputs_equal, input_finite, provenance = _real_batch(arm)
    one = cuda_batch(batch, 1)
    model = model.cuda().to(memory_format=torch.channels_last).eval()
    ema.module = ema.module.cuda().to(memory_format=torch.channels_last).eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        model_outputs = tuple(t.detach().cpu() for t in forward_batch(model, one, "cuda", True))
        ema_outputs = tuple(t.detach().cpu() for t in forward_batch(ema.module, one, "cuda", True))
    output_equal = identical_outputs(model_outputs, ema_outputs)
    if not output_equal:
        raise ValueError("zero-step model and EMA outputs differ")

    report.update({
        "arm": arm,
        "manifest_sha256": sha256(root / "code_manifest.sha256"),
        "donor_sha256": donor["sha256"],
        "derived_init_path": init_record["path"],
        "derived_init_sha256": init_record["sha256"],
        "selected_state": "ema",
        "fresh_optimizer_scaler_scheduler": True,
        "model_zero_step_selected_ema_equal": model_equal,
        "ema_zero_step_selected_ema_equal": ema_equal,
        "model_ema_outputs_equal": output_equal,
        "paired_inputs_equal": paired_inputs_equal,
        "input_finite": input_finite,
        "gpu": torch.cuda.get_device_name(0),
        "node": socket.gethostname(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "deploy_cap_gate_status": "missing_not_blocking_ordinary_training",
        "deploy_cap_gate_note": "Exact np.partition deploy-cap validation is not implemented in this bundle.",
        **provenance,
    })
    probability = torch.sigmoid(model_outputs[0][0, 0].float()).numpy()
    report.update(postprocess_timing(
        probability,
        (int(batch["orig_h"][0]), int(batch["orig_w"][0])),
    ))
    report.update(resources(model, one))
    del ema, one, model_outputs, ema_outputs
    full = cuda_batch(batch)
    report.update(training_step(model, full, arm))
    report["preflight_model_discarded_before_training"] = True
    del model, full, checkpoint, original, selected_ema
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=DONORS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--derived-init", type=Path, required=True)
    args = parser.parse_args()
    run_with_report(
        args.output,
        lambda report: _run_preflight(root, args.arm, args.output, args.derived_init, report),
    )


if __name__ == "__main__":
    main()
