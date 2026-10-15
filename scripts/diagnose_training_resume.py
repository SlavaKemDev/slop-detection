"""Four TRAIN batches per independent state/optimizer case; write JSON only.

Server: bash scripts/run_comet.sh scripts/diagnose_training_resume.py --checkpoint
.../last.pth --index .../index.csv --data ... --out .../resume-diagnostic
Fresh optimizer cases reset moments, preserving the saved LR/scheduler clock.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from aic.data import DatasetConfig, ManipulationDataset, make_balanced_sampler
from aic.engine import clip_gradients, cosine_scheduler_with_warmup, seed_worker, set_seed
from aic.losses import SegmentationLoss
from aic.model import BayarConv2d, build_model
from aic.sources import make_source
from aic.train import build_optimizer
from scripts.log_final_submission import sha256


def bad_names(items):
    return [name for name, value in items if value is not None and not torch.isfinite(value).all()]


def fp32_batchnorm_hooks(model):
    """Diagnostic only: cast BN inputs to FP32 and restore their output dtype."""
    dtypes, handles = {}, []
    def before(module, inputs):
        dtypes[module] = inputs[0].dtype
        return (inputs[0].float(), *inputs[1:])
    def after(module, inputs, output):
        return output.to(dtypes.pop(module))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            handles.extend((module.register_forward_pre_hook(before), module.register_forward_hook(after)))
    return handles


def gradient_diagnostics(model):
    """Distinguish invalid elements from overflow of a finite FP32 L2 norm."""
    rows, squares = [], []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        if torch.isfinite(gradient).all():
            norm = torch.linalg.vector_norm(gradient, dtype=torch.float64)
            squares.append(norm.square())
            rows.append({"name": name, "max_abs": gradient.abs().max().item(), "norm_fp64": norm.item()})
    return {"largest_finite_gradients": sorted(rows, key=lambda row: row["norm_fp64"], reverse=True)[:8],
            "finite_gradients_norm_fp64": torch.stack(squares).sum().sqrt().item() if squares else 0.}


def initial_diagnostics(model, optimizer):
    result = {"nonfinite_model": bad_names(model.state_dict().items()), "bayar": {}, "bn_var": {}, "adam_sq": {}}
    number = lambda value: float(value) if math.isfinite(float(value)) else str(float(value))
    for name, module in model.named_modules():
        if isinstance(module, BayarConv2d):
            weight = module.weight.detach().clone()
            weight[:, :, module.center, module.center] = 0
            denom = weight.sum((2, 3)) + 1e-8
            result["bayar"][name] = {"denom_min_abs": number(denom.abs().min()), "denom_min": number(denom.min())}
    for name, value in model.named_buffers():
        if name.endswith("running_var"):
            result["bn_var"][name] = number(value.min())
    for name, parameter in model.named_parameters():
        square = optimizer.state.get(parameter, {}).get("exp_avg_sq")
        if square is not None:
            result["adam_sq"][name] = {"min": number(square.min()), "negative": int((square < 0).sum())}
    return result


def diagnose_case(model, optimizer, loader, criterion, device, *, steps=4,
                  amp_dtype=torch.bfloat16, channels_last=False, router_weight=.2,
                  scheduler=None, scaler=None):
    model.train()
    scaler = scaler or torch.amp.GradScaler(device, enabled=False)
    result = {"initial": initial_diagnostics(model, optimizer), "successful_steps": 0, "batches": []}
    for batch in itertools.islice(loader, steps):
        stage, record = "forward", {"step": len(result["batches"]) + 1, "lr": optimizer.param_groups[0]["lr"]}
        result["batches"].append(record)
        if "index" in batch:
            record["train_indices"] = batch["index"].tolist()
        try:
            images, masks, labels = (batch[key].to(device) for key in ("image", "mask", "label"))
            if channels_last:
                images = images.to(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=device.startswith("cuda")):
                if getattr(model, "num_experts", 1) > 1:
                    expert = batch["expert"].to(device)
                    known = expert >= 0
                    routes = torch.where(known, expert, torch.randint(model.num_experts, expert.shape, device=device))
                    mask, cls, router = model(images, expert_index=routes, return_router=True)
                    record["routes"] = routes.tolist()
                else:
                    mask, cls = model(images)
                    router = None
                loss, parts = criterion(mask, cls, masks, labels)
                if router is not None and known.any():
                    route_loss = F.cross_entropy(router[known], expert[known])
                    loss = loss + router_weight * route_loss
                    parts.update(router_loss=route_loss.detach().item(), total=loss.detach().item())
            record["loss_parts"] = {key: value if math.isfinite(value) else str(value) for key, value in parts.items()}
            invalid = bad_names((("image", images), ("mask_target", masks), ("label", labels),
                                 ("mask_logits", mask), ("cls_logits", cls), ("router_logits", router), ("loss", loss)))
            invalid += bad_names(model.named_buffers())
            if invalid:
                record.update(failure_stage=stage, nonfinite=invalid)
                break
            stage = "backward"
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            invalid = bad_names((name, parameter.grad) for name, parameter in model.named_parameters())
            if invalid:
                record.update(failure_stage=stage, nonfinite=invalid, **gradient_diagnostics(model))
                break
            record["gradient_norm"] = clip_gradients(model.parameters(), 1., error_if_nonfinite=True).item()
            stage = "optimizer"
            scaler.step(optimizer)
            scaler.update()
            invalid = bad_names(model.state_dict().items())
            names = {id(parameter): name for name, parameter in model.named_parameters()}
            invalid += bad_names((names[id(parameter)] + "/" + key, value)
                                 for parameter, state in optimizer.state.items() for key, value in state.items()
                                 if torch.is_tensor(value))
            if invalid:
                record.update(failure_stage=stage, nonfinite=invalid)
                break
            if scheduler is not None:
                scheduler.step()
            result["successful_steps"] += 1
        except Exception as exc:
            record.update(failure_stage=stage, error=f"{type(exc).__name__}: {exc}")
            if stage == "backward":
                record.update(**gradient_diagnostics(model))
            break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "index", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=None, help="smaller diagnostic batch when another model is training")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--fp32-batchnorm", action="store_true", help="diagnose FP32 BN arithmetic only; no checkpoint export")
    parser.add_argument("--comet-project", default="aiijc26-slava-stage2-eda-moe")
    args = parser.parse_args()
    if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
        raise RuntimeError("Comet credentials must be inherited from run_comet.sh")
    torch.set_num_threads(4)
    torch.multiprocessing.set_sharing_strategy("file_system")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved = checkpoint["args"]
    if type(saved.get("mean_experts", False)) is not bool or saved.get("mean_experts", False):
        raise ValueError("mean_experts checkpoints are inference-only; training diagnostics are forbidden")
    batch_size = saved["batch_size"] if args.batch_size is None else args.batch_size
    if batch_size < 1 or args.steps < 1:
        raise ValueError("Diagnostic batch size and step count must be positive")
    manifest_sha = hashlib.sha256(args.index.read_bytes()).hexdigest()
    if manifest_sha != checkpoint["manifest_sha256"] or not saved["prepared_index"] or saved.get("limit_train"):
        raise ValueError("Expected the full fixed training manifest from this checkpoint")
    index = pd.read_csv(args.index, keep_default_na=False)
    if not set(index.stage).issubset({"stage1", "stage2"}) or not set(index.split).issubset({"train", "val"}) or index.groupby("group").split.nunique().max() > 1:
        raise ValueError("Invalid training manifest or cross-fold groups")
    train = index[index.split.eq("train")].reset_index(drop=True)
    train["expert"] = np.where(train.label.eq(0), -1, train.source.str.startswith("flux").astype(int))
    train.loc[train.mask_path.eq(""), "mask_path"] = None
    if saved.get("preprocessed"):
        train["recompress"] = 0
    if args.out.exists():
        raise FileExistsError("Use a fresh diagnostic output directory")
    args.out.mkdir(parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.bfloat16 if checkpoint["amp_dtype"] == "bfloat16" else torch.float16
    report = {"manifest_sha256": manifest_sha, "checkpoint_sha256": sha256(args.checkpoint),
              "checkpoint_epoch": checkpoint["epoch"], "train_rows": len(train),
              "batch_size": batch_size, "parent_batch_size": saved["batch_size"], "steps": args.steps,
              "amp_dtype": checkpoint["amp_dtype"], "device": device, "num_workers": args.num_workers, "seed": saved["seed"],
              "fp32_batchnorm": args.fp32_batchnorm,
              "encoder_normalization": saved.get("encoder_normalization", False),
              "forensic_fusion": saved.get("forensic_fusion", False),
              "encoder_lr_scale": saved.get("encoder_lr_scale", 1.),
              "v5_core_loss": saved.get("v5_core_loss", False),
              "decoder_channels": list(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
              "test_accessed": False, "validation_evaluated": False, "fresh_optimizer_policy": "saved LR and schedule, reset moments", "cases": {}}
    from comet_ml import Experiment
    experiment = Experiment(project_name=args.comet_project, workspace=os.environ["COMET_WORKSPACE"],
                            auto_metric_logging=False, auto_param_logging=False, log_code=False, log_env_details=False, log_env_host=False)
    experiment.set_name("moe-resume-numerical-diagnostic")
    try:
        for name, state, resume in (("raw_resumeoptim", "model", True), ("raw_freshoptim", "model", False), ("ema_freshoptim", "ema", False)):
            model = optimizer = scheduler = scaler = loader = dataset = None
            bn_hooks = []
            try:
                set_seed(saved["seed"])
                source = make_source(str(args.data))
                dataset = ManipulationDataset(train, source, make_source(saved["mask_data"]) if saved.get("mask_data") else source,
                    DatasetConfig(size=saved["size"], train=True, aug_preset=saved["aug_preset"], seed=saved["seed"], stage2_aug_preset=saved.get("stage2_aug_preset")))
                sampler = make_balanced_sampler(train, saved["neg_fraction"], saved["seed"], num_samples=saved["epoch_samples"],
                    stage2_fraction=saved["stage2_fraction"], stage1_official_neg_fraction=saved.get("stage1_official_neg_fraction"))
                loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=sampler is None,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0,
                    worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(saved["seed"]))
                model = build_model(encoder=saved["encoder"], decoder=saved["decoder"], encoder_weights=None,
                    use_forensic_stem=not saved["no_forensic_stem"], num_experts=saved["num_experts"],
                    encoder_normalization=saved.get("encoder_normalization", False),
                    forensic_fusion=saved.get("forensic_fusion", False),
                    decoder_channels=tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16))),
                    img_size=saved["size"] if saved.get("forensic_fusion", False) else None).to(device)
                if saved["channels_last"]:
                    model = model.to(memory_format=torch.channels_last)
                model.load_state_dict(checkpoint[state], strict=True)
                if args.fp32_batchnorm:
                    bn_hooks = fp32_batchnorm_hooks(model)
                optimizer = build_optimizer(model, saved["lr"], saved["weight_decay"], saved.get("encoder_lr_scale", 1.))
                parent_samples = len(sampler) if sampler is not None else len(dataset)
                total = (parent_samples // saved["batch_size"]) * saved["epochs"]
                scheduler = cosine_scheduler_with_warmup(optimizer, total, int(total * saved["warmup_ratio"]))
                optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer"]))
                scheduler.load_state_dict(checkpoint["scheduler"])
                if not resume:
                    optimizer.state.clear()
                scaler = torch.amp.GradScaler(device, enabled=device == "cuda" and amp == torch.float16)
                scaler.load_state_dict(checkpoint["scaler"])
                criterion = SegmentationLoss(saved["bce_weight"], saved["dice_weight"], saved["cls_weight"], saved["focal"],
                                             positive_only_dice=saved.get("positive_only_dice", False),
                                             v5_core_loss=saved.get("v5_core_loss", False))
                report["cases"][name] = diagnose_case(model, optimizer, loader, criterion, device, amp_dtype=amp,
                    channels_last=saved["channels_last"], router_weight=saved["router_weight"], scheduler=scheduler, scaler=scaler,
                    steps=args.steps)
                print(json.dumps({"case": name, "successful_steps": report["cases"][name]["successful_steps"], "last_batch": report["cases"][name]["batches"][-1:]}), flush=True)
            except Exception as exc:
                report["cases"][name] = {"failure_stage": "setup_or_data", "error": f"{type(exc).__name__}: {exc}"}
            finally:
                for handle in bn_hooks:
                    handle.remove()
                del model, optimizer, scheduler, scaler, loader, dataset
                path = args.out / "diagnostic.json"
                path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        report["comet_url"] = experiment.url
        path = args.out / "diagnostic.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        experiment.log_parameters({key: value for key, value in report.items() if key != "cases"})
        experiment.log_asset(str(path))
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
