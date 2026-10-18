"""Обучение объединённой MaxViT-576 модели с auto-data и Comet ML."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from .bootstrap import ensure_dataset, find_train_root
from .data import DatasetConfig, ManipulationDataset, encoder_preprocessing, make_balanced_sampler
from .engine import (aic_from_stats, collect_val_stats, cosine_scheduler_with_warmup,
                     forward_batch, memory_report, preserved_rng,
                     seed_worker, set_seed, train_one_epoch, tune_thresholds)
from .index import (
    build_index,
    describe_three_way_split,
    filter_train_groups,
    filter_expert_training,
    make_three_way_split,
)
from .losses import SegmentationLoss
from .model import ModelEma, build_model
from .moe import ROUTE_OBVIOUS, ROUTE_SUBTLE
from .paths import ProjectPaths
from .prepare import prepare_index
from .sources import make_source
from .tracking import CometTracker

ARCHITECTURE_VERSION = 3


def _architecture_version(args: argparse.Namespace) -> int:
    if args.expert_role != "general":
        return 6
    return 5 if args.forensic_size is not None else ARCHITECTURE_VERSION


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--data", default=None, help="готовый train root; иначе auto-download")
    parser.add_argument("--train-data", default=None,
                        help="отдельный источник train; по умолчанию --data")
    parser.add_argument("--val-data", default=None,
                        help="отдельный источник val; по умолчанию --data")
    parser.add_argument("--mask-data", default=None)
    parser.add_argument("--index", default=None, help="готовый расширенный train.csv")
    parser.add_argument("--out", default=None, help="checkpoint dir")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--run-name", default="maxvit576-combined")
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--extract-workers", type=int, default=8)
    parser.add_argument("--prepare-workers", type=int, default=8)
    parser.add_argument("--no-auto-data", action="store_true")

    parser.add_argument("--encoder", default="tu-maxvit_tiny_tf_512.in1k")
    parser.add_argument("--architecture", choices=["combined"], default="combined")
    parser.add_argument("--encoder-weights", default="imagenet")
    parser.add_argument("--decoder", default="unet")
    parser.add_argument("--decoder-channels", type=int, nargs="+",
                        default=[128, 64, 32, 16, 8])
    parser.add_argument("--size", type=int, default=576)
    parser.add_argument("--forensic-size", type=int, default=None,
                        help="independent raw RGB input for the existing forensic branch")
    parser.add_argument("--augmentation-size", type=int, default=None,
                        help="shared train augmentation canvas before deriving input views")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--input-unshuffle", type=int, default=1,
                        help="feed an r*size RGB as pixel_unshuffle(r) channels; mask stays at size")
    parser.add_argument("--native-crop", action="store_true",
                        help="train on native-resolution size crops (ROI refiner); val stays full frame")
    parser.add_argument("--shift-max", type=int, default=0,
                        help="paired native crops with integer offsets up to this many pixels")
    parser.add_argument("--shift-consistency-weight", type=float, default=0.0)
    parser.add_argument("--shift-consistency-halo", type=int, default=16)
    parser.add_argument("--deterministic", action="store_true",
                        help="strict deterministic kernels and independently seeded epochs; resume at epoch boundaries")
    parser.add_argument("--roi-validation-a", default=None,
                        help="frozen A448: select B checkpoints by the deployed no-gate ROI pipeline")
    parser.add_argument("--teacher", default=None,
                        help="frozen checkpoint to distil from (its own input size, same augmented frame)")
    parser.add_argument("--kd-weight", type=float, default=0.0)
    parser.add_argument("--resample-aug", type=float, default=0.0,
                        help="probability of resampling any train frame to a nearby odd size + q100 re-save")
    parser.add_argument("--fit-1024", type=float, default=0.0,
                        help="probability of resampling any train frame to longer side 1024 (as all stage2 test "
                             "frames), jittered shorter side, q100 re-save")
    parser.add_argument("--synth-prob", type=float, default=0.0,
                        help="probability that a clean train frame becomes a synthetic edit (aic.data.synthesize_edit)")
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--no-forensic-stem", "--no-forensic-branch",
                        dest="no_forensic_stem", action="store_true")
    parser.add_argument("--forensic-activation", default="abs",
                        choices=["abs", "logabs", "square", "tlu"])
    attention = parser.add_mutually_exclusive_group()
    attention.add_argument("--decoder-attention", dest="no_decoder_attention",
                           action="store_false")
    attention.add_argument("--no-decoder-attention", dest="no_decoder_attention",
                           action="store_true")
    parser.set_defaults(no_decoder_attention=True)
    parser.add_argument("--no-deep-supervision", action="store_true")
    parser.add_argument("--classifier-mode", default="encoder",
                        choices=["encoder", "detached_mask", "joint_mask"])
    parser.add_argument("--mask-evidence-fraction", type=float, default=0.005)
    parser.add_argument("--image-classifier", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="disable inside standalone MoE experts; router owns this decision")
    parser.add_argument("--expert-role", choices=["general", "subtle", "obvious"],
                        default="general")
    parser.add_argument("--subtle-max-area", type=float, default=0.12)
    parser.add_argument("--obvious-min-area", type=float, default=0.04)
    parser.add_argument("--expert-route-area", type=float, default=0.08,
                        help="deployed subtle/obvious boundary for checkpoint selection")
    parser.add_argument("--val-route-manifest", default=None,
                        help="router predictions on calibration; required for MoE experts")

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lr-schedule", default="cosine",
                        choices=["cosine", "linear", "constant", "wsd"])
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampler-seed", type=int, default=None,
                        help="train sampler RNG seed; defaults to --seed")

    parser.add_argument("--neg-fraction", type=float, default=0.10)
    parser.add_argument("--no-src-negatives", action="store_true")
    parser.add_argument("--src-negative-limit", type=int, default=None)
    parser.add_argument("--small-boost", type=float, default=0.0)
    parser.add_argument("--val-ratio", type=float, default=0.06)
    parser.add_argument("--holdout-ratio", type=float, default=0.06)
    parser.add_argument("--stage1-neg-val-ratio", type=float, default=0.20)
    parser.add_argument("--stage1-neg-holdout-ratio", type=float, default=0.20)
    parser.add_argument("--holdout-generators", default=None)
    parser.add_argument("--stage2-fraction", type=float, default=None,
                        help="доля stage2 внутри позитивов и внутри негативов сэмплера")
    parser.add_argument("--fpr-neg-kinds", default="stage1_neg",
                        help="виды негативов для FPR при подборе порогов, через запятую")

    parser.add_argument("--cls-weight", type=float, default=0.5)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--focal", action="store_true")
    parser.add_argument("--lovasz-weight", type=float, default=0.5)
    parser.add_argument("--aux-weight", type=float, default=0.25)
    parser.add_argument("--edge-weight", type=float, default=0.2)
    parser.add_argument("--positive-only-mask-loss", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--negative-area-weight", type=float, default=0.1)
    parser.add_argument("--negative-area-target", type=float, default=0.005)
    parser.add_argument("--boundary-radius", type=int, default=2)
    parser.add_argument("--soft-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.999)

    parser.add_argument("--aug-preset", default="mild_freq",
                        choices=["base", "mild_freq", "no_freq", "strong_freq", "shift",
                                 "cutout", "strong_geom"])
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--epoch-samples", type=int, default=50_000)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--train-groups-file", default=None,
                        help="фиксированный список train-групп, по одной на строку")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--init-relaxed", action="store_true")
    parser.add_argument("--eval-before-train", action="store_true",
                        help="save native zero-step baseline without advancing training RNG")
    parser.add_argument("--hf-repo", default=None)

    parser.add_argument("--comet", action=argparse.BooleanOptionalAction, default=None,
                        help="auto: включить при наличии COMET_API_KEY")
    parser.add_argument("--comet-project", default="aic-digital-detective")
    parser.add_argument("--comet-workspace", default=None)
    parser.add_argument("--comet-name", default=None)
    parser.add_argument("--comet-mode", default="auto",
                        choices=["auto", "online", "offline", "disabled"])
    parser.add_argument("--comet-tags", nargs="*", default=[])
    parser.add_argument("--comet-log-checkpoints", action="store_true")
    parser.add_argument("--comet-samples-per-class", type=int, default=1,
                        help="фиксированных positive/negative из train и val на эпоху")
    args = parser.parse_args()
    if args.shift_consistency_weight < 0 or args.shift_consistency_halo < 0:
        parser.error("shift consistency weight and halo must be nonnegative")
    if args.shift_consistency_weight and not args.shift_max:
        parser.error("--shift-consistency-weight requires --shift-max")
    if args.shift_max and 2 * (args.shift_consistency_halo + args.shift_max) >= args.size:
        parser.error("shift and halo leave no common crop interior")
    if args.resume and args.init_relaxed:
        parser.error("resume must load the full model/optimizer state strictly; omit --init-relaxed")
    if args.roi_validation_a and not (args.native_crop and args.size == 384):
        parser.error("--roi-validation-a requires the native B384 recipe")
    if args.forensic_size is not None and args.no_forensic_stem:
        parser.error("--forensic-size requires combined architecture with forensic branch")
    if args.expert_role != "general" and args.image_classifier:
        parser.error("standalone MoE experts require --no-image-classifier")
    if args.expert_role != "general" and args.init_from:
        parser.error("MoE experts are trained from pretrained encoder weights; use only --resume")
    if args.expert_role != "general" and not args.val_route_manifest:
        parser.error("MoE experts require --val-route-manifest from the frozen router")
    if not args.obvious_min_area < args.expert_route_area < args.subtle_max_area:
        parser.error("expert route boundary must lie inside the train overlap")
    try:
        DatasetConfig(size=args.size, forensic_size=args.forensic_size,
                      augmentation_size=args.augmentation_size, input_scale=args.input_unshuffle,
                      native_crop=args.native_crop, shift_max=args.shift_max,
                      aug_preset=args.aug_preset, teacher_size=1 if args.teacher else None,
                      resample_aug=args.resample_aug, fit1024=args.fit_1024)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def _resolved_sampler_seed(args: argparse.Namespace) -> int:
    """Keep historical sampling unless a run explicitly overrides its sampler RNG."""
    return args.seed if args.sampler_seed is None else args.sampler_seed


def _resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path, ProjectPaths]:
    paths = ProjectPaths.from_root(args.project_root, data=args.data_root)
    paths.create()
    if args.data and args.index:
        # multi:<root>,<root> is a source spec for make_source, not a filesystem path
        data = args.data if args.data.startswith("multi:") else Path(args.data).expanduser().resolve()
        return data, Path(args.index).expanduser().resolve(), paths
    if args.no_auto_data:
        raise ValueError("задайте одновременно --data и --index либо уберите --no-auto-data")
    ensure_dataset(
        paths, ("train",), download_workers=args.download_workers,
        extract_workers=args.extract_workers,
    )
    data_root, _ = find_train_root(paths.raw)
    index_path = prepare_index(data_root, paths.index, args.prepare_workers)
    return data_root, index_path, paths


def _load_relaxed(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    own = model.state_dict()
    # Принимаем как обычный state_dict, так и веса из DDP/torch.compile.
    for prefix in ("module.", "_orig_mod."):
        if state and all(key.startswith(prefix) for key in state):
            state = {key.removeprefix(prefix): value for key, value in state.items()}
    for key, value in list(state.items()):
        mine = own.get(key)
        # 3-channel stem from a regular checkpoint -> pixel_unshuffle stem (see --input-unshuffle)
        if (mine is not None and mine.ndim == 4 and value.ndim == 4 and mine.shape[1] != value.shape[1]
                and mine.shape[1] % value.shape[1] == 0 and mine.shape[0] == value.shape[0]
                and mine.shape[2:] == value.shape[2:]):
            r2 = mine.shape[1] // value.shape[1]
            state = {**state, key: value.repeat_interleave(r2, dim=1) / r2}
            print(f"relaxed load: {key} expanded {tuple(value.shape)} -> {tuple(mine.shape)}", flush=True)
        elif (mine is not None and key.endswith("relative_position_bias_table") and mine.shape != value.shape
              and mine.shape[0] == value.shape[0]):
            # MaxViT at another img_size: bicubic resize of the relative position bias table
            resized = F.interpolate(value[None].float(), size=mine.shape[-2:], mode="bicubic",
                                    align_corners=False)[0].to(value.dtype)
            state = {**state, key: resized}
    compatible = {
        key: value for key, value in state.items()
        if key in own and own[key].shape == value.shape
    }
    model.load_state_dict(compatible, strict=False)
    skipped = len(own) - len(compatible)
    print(f"relaxed load: {len(compatible)}/{len(own)} тензоров, пропущено {skipped}", flush=True)


def _make_optimizer(model: torch.nn.Module, args: argparse.Namespace, device: str):
    encoder, rest = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("net.encoder"):
            encoder.append(parameter)
        else:
            rest.append(parameter)
    groups = []
    if encoder:
        groups.append({"name": "encoder", "params": encoder,
                       "lr": args.lr * args.encoder_lr_scale})
    if rest:
        groups.append({"name": "rest", "params": rest, "lr": args.lr})
    print("optimizer groups: " + ", ".join(
        f"{group['name']}={group['lr']:.2e} ({len(group['params'])} tensors)"
        for group in groups
    ), flush=True)
    kwargs = {"lr": args.lr, "weight_decay": args.weight_decay}
    if device == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(groups, **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(groups, **kwargs)


def _validation_slices(stats, best: dict, metadata: pd.DataFrame) -> dict[str, float]:
    """Dice по размерам GT и доля полных промахов для Comet/error analysis."""
    threshold_index = int(np.argmin(np.abs(stats.thresholds - best["threshold"])))
    dice = stats.dice[:, threshold_index].copy()
    predicted_area = stats.area[:, threshold_index]
    suppressed = ((stats.cls_prob < best["cls_threshold"]) |
                  (predicted_area < best["min_area"]))
    dice[suppressed] = 0.0
    positive = stats.label > 0.5
    gt_area = pd.to_numeric(metadata["area_frac"], errors="coerce").fillna(0).to_numpy()
    buckets = (
        ("lt_1pct", 0.0, 0.01),
        ("1_3pct", 0.01, 0.03),
        ("3_8pct", 0.03, 0.08),
        ("8_16pct", 0.08, 0.16),
        ("16_30pct", 0.16, 0.30),
        ("gte_30pct", 0.30, float("inf")),
    )
    result = {}
    for name, lower, upper in buckets:
        selected = positive & (gt_area >= lower) & (gt_area < upper)
        if selected.any():
            result[f"dice_area/{name}"] = float(dice[selected].mean())
            result[f"count_area/{name}"] = int(selected.sum())
    if positive.any():
        result["diagnostics/complete_miss_rate"] = float((dice[positive] < 0.1).mean())
        result["diagnostics/median_dice"] = float(np.median(dice[positive]))
    source = metadata["source"].astype(str).to_numpy()
    for name in np.unique(source[positive]):
        result[f"dice_source/{name}"] = float(dice[positive & (source == name)].mean())
    return result


def _expert_route_aic(stats, best: dict, metadata: pd.DataFrame, role: str,
                      predicted_routes: np.ndarray) -> float:
    """Checkpoint score on positives actually sent here by the frozen router."""
    if role == "general":
        return float(best["aic"])
    threshold_index = int(np.argmin(np.abs(stats.thresholds - best["threshold"])))
    dice = stats.dice[:, threshold_index].copy()
    area = stats.area[:, threshold_index].copy()
    suppressed = area < best["min_area"]
    dice[suppressed] = 0.0
    area[suppressed] = 0.0
    labels = stats.label > 0.5
    expected_route = ROUTE_SUBTLE if role == "subtle" else ROUTE_OBVIOUS
    routed_positive = labels & (predicted_routes == expected_route)
    if not routed_positive.any():
        return 0.0
    official_negative = (~labels) & (predicted_routes == expected_route)
    if stats.kind is not None:
        official_negative &= stats.kind == "stage1_neg"
    dice_pos = float(dice[routed_positive].mean())
    fpr = float((area[official_negative] >= 0.01).mean()) if official_negative.any() else 0.0
    specificity = 1.0 - fpr
    return 2 * dice_pos * specificity / (dice_pos + specificity + 1e-12)


def _tune_expert_route(stats, metadata: pd.DataFrame, role: str,
                       predicted_routes: np.ndarray) -> dict[str, float]:
    """Tune diagnostics on the frozen router's actual calibration slice."""
    best = {"expert_route_aic": -1.0}
    for threshold in stats.thresholds:
        for min_area in (0.0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01):
            candidate = {"threshold": float(threshold), "min_area": min_area}
            score = _expert_route_aic(stats, candidate, metadata, role, predicted_routes)
            if score > best["expert_route_aic"]:
                best = {
                    "expert_route_aic": score,
                    "expert_route_threshold": float(threshold),
                    "expert_route_min_area": float(min_area),
                }
    return best


def _load_validation_routes(path: str, validation: pd.DataFrame) -> np.ndarray:
    """Load router decisions and fail closed if the split/order has drifted."""
    manifest = pd.read_csv(path, low_memory=False)
    required = {"img_path", "group", "predicted_route"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"route manifest is missing {sorted(required - set(manifest.columns))}")
    if len(manifest) != len(validation):
        raise ValueError("route manifest and calibration split have different lengths")
    for key in ("img_path", "group"):
        if not np.array_equal(
            manifest[key].astype(str).to_numpy(), validation[key].astype(str).to_numpy()
        ):
            raise ValueError(f"route manifest does not match calibration order: {key}")
    routes = pd.to_numeric(manifest["predicted_route"], errors="raise").to_numpy(np.int64)
    if not np.isin(routes, (0, ROUTE_SUBTLE, ROUTE_OBVIOUS)).all():
        raise ValueError("route manifest contains an invalid route")
    return routes


def _select_fixed_samples(
    train_index: pd.DataFrame,
    val_index: pd.DataFrame,
    samples_per_class: int,
    seed: int,
) -> list[dict]:
    """Один раз выбрать стабильные примеры для визуального контроля эпох."""
    if samples_per_class <= 0:
        return []
    result: list[dict] = []
    offsets = {("train", "positive"): 0, ("train", "negative"): 1,
               ("test", "positive"): 2, ("test", "negative"): 3}
    for split, table in (("train", train_index), ("test", val_index)):
        for class_name, label in (("positive", 1), ("negative", 0)):
            candidates = table[table["label"] == label]
            # Для negative показываем официальный stage1, если он есть, а не
            # искусственно добавленный pristine src-negative.
            official = candidates[candidates["kind"] == "stage1_neg"]
            if label == 0 and not official.empty:
                candidates = official
            if candidates.empty:
                print(f"Comet samples: нет {split}/{class_name}", flush=True)
                continue
            candidate_indices = candidates.sort_values("img_path").index.to_numpy()
            rng = np.random.default_rng(seed + 10_000 * offsets[(split, class_name)])
            selected = rng.choice(
                candidate_indices,
                size=min(samples_per_class, len(candidate_indices)),
                replace=False,
            )
            for number, dataset_index in enumerate(np.atleast_1d(selected), start=1):
                row = table.loc[int(dataset_index)]
                suffix = f"_{number}" if samples_per_class > 1 else ""
                result.append({
                    "split": split,
                    "class": class_name,
                    "name": f"{split}/{class_name}{suffix}",
                    "dataset_index": int(dataset_index),
                    "img_path": str(row["img_path"]),
                    "kind": str(row["kind"]),
                    "label": int(row["label"]),
                })
    return result


def _overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    output = image.copy()
    selected = mask.astype(bool)
    if selected.any():
        output[selected] = np.clip(
            output[selected].astype(np.float32) * 0.55
            + np.asarray(color, dtype=np.float32) * 0.45,
            0, 255,
        ).astype(np.uint8)
    return output


def _sample_panel(
    image: np.ndarray,
    gt: np.ndarray,
    prediction: np.ndarray,
    *,
    cls_probability: float,
    predicted_area: float,
    dice: float | None,
) -> Image.Image:
    """Собрать input / GT / prediction в один удобный Comet asset."""
    panels = [image, _overlay(image, gt, (0, 220, 70)),
              _overlay(image, prediction, (255, 55, 55))]
    height, width = image.shape[:2]
    header = 42
    canvas = Image.new("RGB", (width * 3, height + header), "white")
    for column, panel in enumerate(panels):
        canvas.paste(Image.fromarray(panel), (column * width, header))
    draw = ImageDraw.Draw(canvas)
    titles = (
        "INPUT",
        "GT (green)",
        f"PRED (red)  cls={cls_probability:.3f} area={predicted_area:.3f}"
        + (f" dice={dice:.3f}" if dice is not None else ""),
    )
    for column, title in enumerate(titles):
        draw.text((column * width + 8, 12), title, fill="black")
    return canvas


@torch.no_grad()
def _log_fixed_samples(
    model: torch.nn.Module,
    datasets: dict[str, ManipulationDataset],
    samples: list[dict],
    tracker: CometTracker,
    *,
    device: str,
    amp_dtype: torch.dtype,
    channels_last: bool,
    epoch: int,
    best: dict,
) -> None:
    if not tracker.enabled or not samples:
        return
    items = [datasets[sample["split"]][sample["dataset_index"]] for sample in samples]
    sample_batch = {"image": torch.stack([item["image"] for item in items])}
    if "forensic_image" in items[0]:
        sample_batch["forensic_image"] = torch.stack([item["forensic_image"] for item in items])
    model.eval()
    with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype,
                        enabled=device.startswith("cuda")):
        mask_logits, cls_logits = forward_batch(model, sample_batch, device, channels_last)
    probabilities = torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0]
    class_probabilities = (
        np.ones(mask_logits.shape[0], dtype=np.float32)
        if cls_logits is None else
        torch.sigmoid(cls_logits.float().flatten()).cpu().numpy()
    )

    metrics: dict[str, float] = {}
    for sample, item, probability, cls_probability in zip(
        samples, items, probabilities, class_probabilities
    ):
        image = np.clip(item["image"].numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
        gt = item["mask"].numpy()[0] > 0.5
        raw_prediction = probability >= best["threshold"]
        raw_area = float(raw_prediction.mean())
        suppressed = (float(cls_probability) < best["cls_threshold"] or
                      raw_area < best["min_area"])
        prediction = np.zeros_like(raw_prediction) if suppressed else raw_prediction
        predicted_area = float(prediction.mean())
        dice = None
        if gt.any():
            dice = float(2 * (prediction & gt).sum() /
                         (prediction.sum() + gt.sum() + 1e-6))
        panel = _sample_panel(
            image, gt, prediction,
            cls_probability=float(cls_probability), predicted_area=predicted_area,
            dice=dice,
        )
        tracker.log_image(
            panel, name=f"fixed/{sample['name']}", step=epoch,
            metadata={
                "epoch": epoch,
                "split": sample["split"],
                "class": sample["class"],
                "img_path": sample["img_path"],
                "kind": sample["kind"],
                "threshold": float(best["threshold"]),
                "cls_threshold": float(best["cls_threshold"]),
                "min_area": float(best["min_area"]),
                "cls_probability": float(cls_probability),
                "raw_predicted_area": raw_area,
                "predicted_area": predicted_area,
                "suppressed": bool(suppressed),
                "dice": dice,
            },
        )
        metric_prefix = "fixed_sample/" + sample["name"]
        metrics[f"{metric_prefix}/cls_probability"] = float(cls_probability)
        metrics[f"{metric_prefix}/predicted_area"] = predicted_area
        if dice is not None:
            metrics[f"{metric_prefix}/dice"] = dice
        else:
            metrics[f"{metric_prefix}/false_alarm"] = float(predicted_area >= 0.01)
    tracker.log_metrics(metrics, step=epoch, epoch=epoch)


def main() -> None:
    args = parse_args()
    if args.deterministic:
        from .reproducibility import configure_determinism
        configure_determinism(args.seed)
    else:
        set_seed(args.seed)
    torch.multiprocessing.set_sharing_strategy("file_system")
    data_root, index_path, paths = _resolve_inputs(args)
    args.data, args.index = str(data_root), str(index_path)
    out_dir = (Path(args.out).expanduser().resolve() if args.out else
               paths.checkpoints / args.run_name)
    log_dir = (Path(args.log_dir).expanduser().resolve() if args.log_dir else
               paths.logs / args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and args.deterministic:
        import hashlib
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved = resume_state["args"]
        ignored = {"resume", "init_from", "init_relaxed", "out", "log_dir", "run_name",
                   "eval_before_train", "project_root", "data_root", "comet_name"}
        changed = [key for key in vars(args) if key not in ignored and saved.get(key) != getattr(args, key)]
        if changed:
            raise ValueError(f"deterministic resume changes configuration: {changed}")
        manifest = out_dir / "reproducibility.json"
        if not manifest.is_file() or resume_state.get("input_manifest_sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest():
            raise ValueError("resume requires the identical reproducibility.json input manifest")
        del resume_state
    config_text = json.dumps(vars(args), indent=2, ensure_ascii=False)
    (out_dir / "config.json").write_text(config_text, encoding="utf-8")
    (log_dir / "config.json").write_text(config_text, encoding="utf-8")

    comet_mode = ("online" if args.comet_mode == "auto" else args.comet_mode)
    tracker = CometTracker(
        enabled=args.comet,
        project_name=args.comet_project,
        workspace=args.comet_workspace,
        experiment_name=args.comet_name or args.run_name,
        mode=comet_mode,
        run_dir=log_dir,
        tags=["maxvit-576", "combined", *args.comet_tags],
    )
    tracker.log_parameters(vars(args))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"device={device}, amp={amp_dtype}, checkpoints={out_dir}, logs={log_dir}", flush=True)

    index = build_index(
        index_path, use_src_negatives=not args.no_src_negatives,
        src_negative_limit=args.src_negative_limit, seed=args.seed,
    )
    generators = ([item.strip() for item in args.holdout_generators.split(",") if item.strip()]
                  if args.holdout_generators else None)
    if "split" in index:
        # Фиксированное командное разбиение из build_stage2_index.py; drop не участвует.
        train_index = index[index["split"] == "train"].reset_index(drop=True)
        val_index = index[index["split"] == "val"].reset_index(drop=True)
        holdout_index = index.iloc[:0]
    else:
        train_index, val_index, holdout_index = make_three_way_split(
            index, val_ratio=args.val_ratio, holdout_ratio=args.holdout_ratio,
            seed=args.seed, stage1_neg_val_ratio=args.stage1_neg_val_ratio,
            stage1_neg_holdout_ratio=args.stage1_neg_holdout_ratio,
            holdout_generators=generators,
        )
    if args.deterministic:
        if set(train_index["group"]) & set(val_index["group"]):
            raise ValueError("train and validation groups overlap")
        if any(any(part.startswith("test_stage") or part in ("test", "test.csv")
                   for part in Path(str(p)).parts) for p in index["img_path"]):
            raise ValueError("test paths are forbidden in the fine-tuning index")
    neg_kinds = tuple(k.strip() for k in args.fpr_neg_kinds.split(",") if k.strip())
    validation_routes = (_load_validation_routes(args.val_route_manifest, val_index)
                         if args.expert_role != "general" else None)
    train_index = filter_expert_training(
        train_index, args.expert_role,
        subtle_max_area=args.subtle_max_area,
        obvious_min_area=args.obvious_min_area,
    )
    if args.train_groups_file:
        requested_groups = Path(args.train_groups_file).read_text(
            encoding="utf-8"
        ).splitlines()
        train_index = filter_train_groups(train_index, requested_groups)
        print(f"train ограничен манифестом: {len(train_index)} строк", flush=True)
    if args.limit_train:
        train_index = train_index.sample(min(args.limit_train, len(train_index)),
                                         random_state=args.seed).reset_index(drop=True)
    if args.limit_val:
        per_kind = max(1, args.limit_val // val_index["kind"].nunique())
        val_index = pd.concat([
            part.sample(min(len(part), per_kind), random_state=args.seed)
            for _, part in val_index.groupby("kind")
        ]).reset_index(drop=True)
    train_index.to_csv(log_dir / "train_split.csv", index=False)
    val_index.to_csv(log_dir / "val_split.csv", index=False)
    holdout_index[["group"]].drop_duplicates().to_csv(
        log_dir / "sealed_holdout_groups.csv", index=False
    )
    print(describe_three_way_split(train_index, val_index, holdout_index), flush=True)
    print(memory_report("после индекса"), flush=True)

    preprocessing = encoder_preprocessing(args.encoder)
    image_source = make_source(data_root)
    train_image_source = make_source(args.train_data) if args.train_data else image_source
    val_image_source = make_source(args.val_data) if args.val_data else image_source
    mask_source = make_source(args.mask_data) if args.mask_data else image_source
    teacher = teacher_size = None
    if args.teacher and args.kd_weight > 0:
        from .roi import load_segmenter
        teacher, teacher_size, _, _ = load_segmenter(args.teacher, device)
        teacher.requires_grad_(False)
        print(f"distillation teacher {args.teacher} at {teacher_size}px, weight {args.kd_weight}", flush=True)
    train_dataset = ManipulationDataset(
        train_index, train_image_source, mask_source,
        DatasetConfig(size=args.size, train=True, aug_preset=args.aug_preset,
                      seed=args.seed, interpolation=preprocessing["interpolation"],
                      soft_mask=args.soft_mask, forensic_size=args.forensic_size,
                      augmentation_size=args.augmentation_size, input_scale=args.input_unshuffle,
                      native_crop=args.native_crop, teacher_size=teacher_size,
                      resample_aug=args.resample_aug, fit1024=args.fit_1024, synth_prob=args.synth_prob,
                      shift_max=args.shift_max),
    )
    val_dataset = ManipulationDataset(
        val_index, val_image_source, mask_source,
        DatasetConfig(size=args.size, train=False, seed=args.seed,
                      interpolation=preprocessing["interpolation"],
                      forensic_size=args.forensic_size, input_scale=args.input_unshuffle),
    )
    fixed_samples = _select_fixed_samples(
        train_index, val_index, args.comet_samples_per_class, args.seed
    )
    (log_dir / "fixed_samples.json").write_text(
        json.dumps(fixed_samples, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    sample_datasets: dict[str, ManipulationDataset] = {}
    if tracker.enabled and fixed_samples:
        sample_datasets = {
            # Без stochastic augmentation: меняется prediction, а не картинка.
            "train": ManipulationDataset(
                train_index, train_image_source, mask_source,
                DatasetConfig(size=args.size, train=False, seed=args.seed,
                              interpolation=preprocessing["interpolation"],
                              forensic_size=args.forensic_size, input_scale=args.input_unshuffle),
            ),
            # В UI называем этот размеченный holdout `test`; конкурсный test
            # во время обучения принципиально не читается.
            "test": val_dataset,
        }
    sampler = make_balanced_sampler(
        train_index, args.neg_fraction, _resolved_sampler_seed(args), args.epoch_samples,
        small_boost=args.small_boost, stage2_fraction=args.stage2_fraction,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler,
        shuffle=sampler is None, num_workers=args.num_workers, pin_memory=True,
        drop_last=True, persistent_workers=args.num_workers > 0 and not args.deterministic,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed) if args.deterministic else None,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0 and not args.deterministic, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed + 1) if args.deterministic else None,
    )

    encoder_weights = (None if (args.resume or args.init_from or
                                args.encoder_weights.lower() == "none")
                       else args.encoder_weights)
    model = build_model(
        architecture="combined",
        encoder=args.encoder, decoder=args.decoder,
        encoder_weights=encoder_weights,
        use_forensic_stem=not args.no_forensic_stem,
        decoder_channels=tuple(args.decoder_channels),
        decoder_attention=None if args.no_decoder_attention else "scse",
        deep_supervision=not args.no_deep_supervision,
        img_size=args.img_size or (args.size if args.encoder.startswith("tu-") else None),
        drop_path_rate=args.drop_path,
        forensic_activation=args.forensic_activation,
        classifier_mode=args.classifier_mode,
        mask_evidence_fraction=args.mask_evidence_fraction,
        forensic_input_size=args.forensic_size,
        image_classifier=args.image_classifier,
        input_unshuffle=args.input_unshuffle,
    ).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEma(model, args.ema_decay) if args.ema_decay else None
    criterion = SegmentationLoss(
        bce_weight=args.bce_weight, dice_weight=args.dice_weight,
        cls_weight=args.cls_weight, use_focal=args.focal,
        aux_weight=args.aux_weight, edge_weight=args.edge_weight,
        lovasz_weight=args.lovasz_weight,
        positive_only_mask_loss=args.positive_only_mask_loss,
        negative_area_weight=args.negative_area_weight,
        negative_area_target=args.negative_area_target,
        boundary_radius=args.boundary_radius,
    )
    optimizer = _make_optimizer(model, args, device)
    total_steps = len(train_loader) * args.epochs
    scheduler = cosine_scheduler_with_warmup(
        optimizer, total_steps, round(total_steps * args.warmup_ratio),
        kind=args.lr_schedule,
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda" and amp_dtype == torch.float16)
    print(memory_report("после модели"), flush=True)

    history: list[dict] = []
    best_aic = -1.0
    start_epoch = 1
    checkpoint_path = args.resume or args.init_from
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise TypeError(f"checkpoint должен быть словарём, получено {type(checkpoint).__name__}")
        state = (checkpoint.get("ema") or checkpoint.get("model") or
                 checkpoint.get("state_dict") or checkpoint)
        if args.shift_max and not args.resume:
            # The released soup stores the actual weights in EMA, with an empty model dict.
            model.load_state_dict(state, strict=True)
            if ema is not None:
                ema.module.load_state_dict(state, strict=True)
        elif args.init_relaxed:
            _load_relaxed(model, state)
            if ema is not None:
                _load_relaxed(ema.module, state)
        else:
            expected_version = _architecture_version(args)
            allowed_versions = {expected_version}
            if args.init_from and not args.resume and expected_version == 5:
                allowed_versions.add(ARCHITECTURE_VERSION)
            if checkpoint.get("architecture_version") not in allowed_versions:
                raise ValueError("несовместимый checkpoint; используйте --init-relaxed")
            if args.resume and args.expert_role != "general":
                saved = checkpoint.get("args", {})
                if (checkpoint.get("component") != "expert" or
                        checkpoint.get("expert_role") != args.expert_role):
                    raise ValueError("expert resume role mismatch")
                for key in ("size", "forensic_size", "augmentation_size",
                            "decoder_channels", "expert_route_area", "val_ratio",
                            "holdout_ratio", "stage1_neg_val_ratio",
                            "stage1_neg_holdout_ratio"):
                    actual, wanted = saved.get(key), getattr(args, key)
                    if key == "decoder_channels" and actual is not None:
                        actual, wanted = tuple(actual), tuple(wanted)
                    if actual != wanted:
                        raise ValueError(f"expert resume changes {key}")
            if args.resume and expected_version == 5:
                saved = checkpoint.get("args", {})
                if any(saved.get(key) != getattr(args, key) for key in
                       ("size", "forensic_size", "augmentation_size")):
                    raise ValueError("resume cannot change the paired-view contract")
            model.load_state_dict(checkpoint["model"])
            if ema is not None:
                if args.resume and not checkpoint.get("ema"):
                    raise ValueError("EMA-enabled resume requires EMA state")
                if checkpoint.get("ema"):
                    ema.module.load_state_dict(checkpoint["ema"])
        if args.resume:
            if "model" not in checkpoint:
                raise ValueError("--resume требует полный checkpoint; raw state_dict годится только для --init-from")
            for key, obj in (("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
                if checkpoint.get(key) is not None:
                    obj.load_state_dict(checkpoint[key])
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            history = checkpoint.get("history", []) or []
            score_key = "expert_route_aic" if args.expert_role != "general" else "aic"
            best_aic = max((row.get(score_key, -1.0) for row in history), default=-1.0)
        print(f"загружен checkpoint {checkpoint_path}; старт с эпохи {start_epoch}", flush=True)

    roi_validator = None
    if args.roi_validation_a:
        from .shift_validation import RoiShiftValidation
        roi_validator = RoiShiftValidation(args.roi_validation_a, val_index, val_image_source,
                                            mask_source, device)
        if args.resume:
            best_aic = max((row["roi_aic"] for row in history), default=-1.0)
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 3)
    initial_aic = None
    if args.eval_before_train:
        print("initial native validation before optimizer steps", flush=True)
        with preserved_rng():
            initial_stats = collect_val_stats(
                ema.module if ema is not None else model, val_loader, device, thresholds,
                amp_dtype, desc="initial-val", kind=val_index["kind"].to_numpy(),
                channels_last=args.channels_last)
        initial_best = tune_thresholds(initial_stats, neg_kinds=neg_kinds)
        initial_best.update(_validation_slices(initial_stats, initial_best, val_index))
        common = aic_from_stats(initial_stats, int(np.argmin(abs(thresholds - .5))),
                                .8, 0, neg_kinds=neg_kinds)
        common.update(threshold=.5, cls_threshold=.8, min_area=0)
        common.update(_validation_slices(initial_stats, common, val_index))
        initial_aic = initial_best["aic"]
        initial = {"tuned": initial_best, "common_050_080": common,
                   "checkpoint": checkpoint_path, "use_ema": ema is not None,
                   "n_validation": len(val_index), "optimizer_steps": 0}
        if roi_validator is not None:
            initial["roi"] = roi_validator(ema.module if ema is not None else model)
        (out_dir / "initial_validation.json").write_text(
            json.dumps(initial, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(out_dir / "initial_validation_stats.npz",
                            thresholds=initial_stats.thresholds, dice=initial_stats.dice,
                            area=initial_stats.area, label=initial_stats.label,
                            cls_prob=initial_stats.cls_prob, kind=initial_stats.kind)
        print("INITIAL_NATIVE " + json.dumps(initial, ensure_ascii=False), flush=True)
        del initial_stats
    for epoch in range(start_epoch, args.epochs + 1):
        if args.deterministic:
            from .reproducibility import seed_epoch
            seed_epoch(train_loader, args.seed, epoch)
        started = time.time()
        losses = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, scaler, ema, amp_dtype, channels_last=args.channels_last,
            ema_source=model, tracker=tracker, epoch=epoch,
            global_step_start=(epoch - 1) * len(train_loader),
            teacher=teacher, kd_weight=args.kd_weight,
            shift_consistency_weight=args.shift_consistency_weight,
            shift_consistency_halo=args.shift_consistency_halo,
        )
        eval_model = ema.module if ema is not None else model
        stats = collect_val_stats(
            eval_model, val_loader, device, thresholds, amp_dtype,
            kind=val_index["kind"].to_numpy(), channels_last=args.channels_last,
        )
        best = tune_thresholds(stats, neg_kinds=neg_kinds)
        best.update(_validation_slices(stats, best, val_index))
        if roi_validator is not None:
            best.update(roi_validator(eval_model))
        if args.expert_role != "general":
            assert validation_routes is not None
            best.update(_tune_expert_route(
                stats, val_index, args.expert_role, validation_routes
            ))
        _log_fixed_samples(
            eval_model, sample_datasets, fixed_samples, tracker,
            device=device, amp_dtype=amp_dtype, channels_last=args.channels_last,
            epoch=epoch, best=best,
        )
        record = {"epoch": epoch, **losses, **best,
                  "seconds": round(time.time() - started, 1)}
        common = aic_from_stats(stats, int(np.argmin(abs(thresholds - .5))), .8, 0,
                                neg_kinds=neg_kinds)
        record.update({"common_050_080/" + key: value for key, value in common.items()})
        if initial_aic is not None:
            record["delta_aic_from_initial_native"] = best["aic"] - initial_aic
        history.append(record)
        tracker.log_metrics({f"epoch/{key}": value for key, value in record.items()
                             if isinstance(value, (int, float))}, epoch=epoch)
        route_metric = (f" route_AIC={best['expert_route_aic']:.5f}"
                        if "expert_route_aic" in best else "")
        print(
            f"эпоха {epoch}/{args.epochs} loss={losses['total']:.4f} "
            f"AIC={best['aic']:.5f} dice={best['dice_pos']:.5f} "
            f"FPR={best['fpr_neg']:.5f} threshold={best['threshold']:.2f} "
            f"cls={best['cls_threshold']:.2f} area={best['min_area']:.3f}"
            f"{route_metric}",
            flush=True,
        )
        (out_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        state = {
            "architecture_version": _architecture_version(args),
            "component": ("expert" if args.expert_role != "general" else "segmenter"),
            "expert_role": args.expert_role,
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.module.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "args": vars(args),
            "best": best,
        }
        if args.deterministic:
            import hashlib
            manifest = out_dir / "reproducibility.json"
            state["input_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None
        checkpoint_tmp = out_dir / "last.pth.tmp"
        torch.save(state, checkpoint_tmp)
        checkpoint_tmp.replace(out_dir / "last.pth")
        if args.shift_max:
            torch.save(state, out_dir / f"epoch_{epoch:02d}.pth")
        selection_score = best.get("roi_aic", best.get("expert_route_aic", best["aic"]))
        if selection_score > best_aic:
            best_aic = selection_score
            torch.save(state, out_dir / "best.pth")
            (out_dir / "best.json").write_text(
                json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            np.savez_compressed(
                out_dir / "validation_stats.npz", thresholds=stats.thresholds,
                dice=stats.dice, area=stats.area, label=stats.label,
                cls_prob=stats.cls_prob, kind=stats.kind,
            )

    if (out_dir / "best.json").is_file():
        tracker.log_asset(out_dir / "best.json")
        tracker.log_asset(out_dir / "history.json")
    if args.comet_log_checkpoints and (out_dir / "best.pth").is_file():
        tracker.log_asset(out_dir / "best.pth", name=f"{args.run_name}-best.pth")
    tracker.end()
    print(f"лучший validation AIC: {best_aic:.5f}; checkpoint: {out_dir / 'best.pth'}", flush=True)

    if args.hf_repo:
        _upload(out_dir, args.hf_repo)


def _upload(out_dir: Path, repository: str) -> None:
    import os
    token = os.environ.get("HF_WRITE_TOKEN")
    if not token:
        print("HF_WRITE_TOKEN не найден, выгрузка checkpoint пропущена", flush=True)
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repository, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(out_dir), repo_id=repository,
                          path_in_repo=out_dir.name)
    except Exception as exc:  # noqa: BLE001
        print(f"выгрузка на HF не удалась: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
