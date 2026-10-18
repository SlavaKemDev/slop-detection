"""Check exact first-step and epoch-resume reproducibility on the real B384 model.

Run on one allocated GPU: python scripts/smoke_shift_gpu.py --checkpoint /path/to/B.pth
Only synthetic RGB/GT pairs are used. The supplied checkpoint is never modified.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

for name in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "ALBUMENTATIONS_OFFLINE",
             "NO_ALBUMENTATIONS_UPDATE"):
    os.environ[name] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, Dataset

from aic.engine import cosine_scheduler_with_warmup, train_one_epoch
from aic.losses import SegmentationLoss
from aic.model import ModelEma, build_model
from aic.reproducibility import configure_determinism, seed_epoch


class SyntheticPair(Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        del index
        canvas = torch.rand(3, 416, 416) * 0.4 + 0.3
        mask = torch.zeros(1, 416, 416)
        mask[:, 80:240, 90:280] = 1
        canvas[0, mask[0].bool()] = 0.9
        return dict(image=canvas[:, 16:400, 16:400], mask=mask[:, 16:400, 16:400],
                    label=torch.ones(1), image_shift=canvas[:, 20:404, 12:396],
                    mask_shift=mask[:, 20:404, 12:396], label_shift=torch.ones(1),
                    shift=torch.tensor([4, -4], dtype=torch.int64))


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(item) for item in value)
    return value


def assert_equal(expected, actual, path="state"):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not torch.equal(expected, actual):
            raise AssertionError(f"Non-identical tensor: {path}")
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f"Different keys: {path}")
        for key in expected:
            assert_equal(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            raise AssertionError(f"Different lengths: {path}")
        for index, (first, second) in enumerate(zip(expected, actual)):
            assert_equal(first, second, f"{path}[{index}]")
    elif expected != actual:
        raise AssertionError(f"Different value: {path}: {expected!r} != {actual!r}")


def make_training_state(parent):
    from aic.train import _make_optimizer

    saved = parent["args"]
    if (saved.get("size") != 384 or saved.get("img_size") != 384
            or saved.get("architecture", "combined") != "combined" or not parent.get("ema")):
        raise ValueError("Expected the selected combined B384 checkpoint with EMA weights")
    model = build_model(
        architecture="combined", encoder=saved["encoder"], decoder=saved["decoder"],
        encoder_weights=None, use_forensic_stem=not saved["no_forensic_stem"],
        decoder_channels=tuple(saved["decoder_channels"]),
        decoder_attention=None if saved.get("no_decoder_attention") else "scse",
        deep_supervision=not saved.get("no_deep_supervision", False), img_size=384,
        drop_path_rate=0.0, forensic_activation=saved.get("forensic_activation", "abs"),
        classifier_mode=saved.get("classifier_mode", "encoder"),
        mask_evidence_fraction=saved.get("mask_evidence_fraction", 0.005),
        forensic_input_size=saved.get("forensic_size"), image_classifier=saved.get("image_classifier", True),
        input_unshuffle=saved.get("input_unshuffle", 1))
    model.load_state_dict(parent["ema"], strict=True)
    model = model.to("cuda", memory_format=torch.channels_last)
    ema = ModelEma(model, decay=0.999)
    optimizer = _make_optimizer(model, SimpleNamespace(lr=1e-5, encoder_lr_scale=1.0,
                                                       weight_decay=0.01), "cuda")
    scheduler = cosine_scheduler_with_warmup(optimizer, total_steps=2, warmup_steps=0)
    # A small initial scale makes the synthetic first step a real update, not an overflow skip.
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    return dict(model=model, ema=ema, optimizer=optimizer, scheduler=scheduler, scaler=scaler)


def snapshot(state):
    return cpu_state({key: (value.module.state_dict() if key == "ema" else value.state_dict())
                      for key, value in state.items()})


def train_step(state, epoch):
    loader = DataLoader(SyntheticPair(), batch_size=1, num_workers=0, shuffle=True)
    seed_epoch(loader, seed=42, epoch=epoch)
    stats = train_one_epoch(
        state["model"], loader, SegmentationLoss(), state["optimizer"], state["scheduler"],
        "cuda", state["scaler"], ema=state["ema"], amp_dtype=torch.float16,
        channels_last=True, epoch=epoch, shift_consistency_weight=1.0, shift_consistency_halo=16)
    torch.cuda.synchronize()
    if not stats or "shift_consistency" not in stats or not all(math.isfinite(v) for v in stats.values()):
        raise AssertionError(f"Invalid supervised/consistency losses: {stats}")
    if not state["optimizer"].state:
        raise AssertionError("The first optimizer update was skipped")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This smoke test requires one allocated CUDA GPU")
    configure_determinism(42)
    parent = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    state = make_training_state(parent)
    first_stats = train_step(state, epoch=0)
    first = snapshot(state)
    if not any(not torch.equal(initial, first["model"][name]) for name, initial in parent["ema"].items()):
        raise AssertionError("The first optimizer update was skipped")
    second_stats = train_step(state, epoch=1)
    expected_second = snapshot(state)
    for name, initial in parent["ema"].items():
        if name.endswith(("running_mean", "running_var", "num_batches_tracked")):
            assert_equal(initial, expected_second["model"][name], name)
    if not any(not torch.equal(first["model"][name], expected_second["model"][name])
               for name in first["model"]):
        raise AssertionError("The second optimizer update was skipped")
    del state
    gc.collect()
    torch.cuda.empty_cache()

    state = make_training_state(parent)
    train_step(state, epoch=0)
    assert_equal(first, snapshot(state), "repeated_first_step")
    del state
    gc.collect()
    torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory(prefix="aic-shift-smoke-") as folder:
        resume_path = Path(folder) / "epoch0.pth"
        torch.save(dict(first, epoch=0), resume_path)
        restored = torch.load(resume_path, map_location="cpu", weights_only=False)
        state = make_training_state(parent)
        for key, obj in state.items():
            (obj.module if key == "ema" else obj).load_state_dict(restored[key])
        train_step(state, epoch=restored["epoch"] + 1)
        assert_equal(expected_second, snapshot(state), "resumed_second_step")
    # Exercise the same FP16 graph validation as the full job before its long data scan.
    import numpy as np
    import pandas as pd
    from PIL import Image
    from aic.shift_validation import RoiShiftValidation
    pixels = np.random.default_rng(42).integers(0, 256, (400, 400, 3), dtype=np.uint8)
    payloads = {}
    for name, array in (("rgb", pixels), ("mask", np.full((400, 400), 255, np.uint8))):
        stream = io.BytesIO()
        Image.fromarray(array).save(stream, "PNG")
        payloads[name] = stream.getvalue()
    source = SimpleNamespace(read=payloads.__getitem__)
    rows = pd.DataFrame(dict(img_path=["rgb", "rgb"], mask_path=[None, "mask"],
                              label=[0, 1], stage=["stage2", "stage2"]))
    validator = RoiShiftValidation(str(args.checkpoint.with_name("A.pth")), rows, source, source, "cuda")
    before_validation = cpu_state(state["ema"].module.state_dict())
    metrics = validator(state["ema"].module)
    assert_equal(before_validation, cpu_state(state["ema"].module.state_dict()), "validation_preserves_ema")
    if not math.isfinite(metrics["roi_aic"]):
        raise AssertionError(f"Invalid graph validation: {metrics}")
    print(json.dumps(dict(status="ok", device=torch.cuda.get_device_name(), size=384,
                          optimizer_steps=4, first_step_equal=True, epoch_resume_equal=True,
                          batchnorm_buffers_unchanged=True, validation_graphs=True, amp="float16",
                          first_losses=first_stats, second_losses=second_stats)), flush=True)


if __name__ == "__main__":
    main()
