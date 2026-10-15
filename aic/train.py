"""Точка входа обучения.

Запускается одинаково локально и на вычислительном сервере; различаются только
пути и параметры командной строки.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import DatasetConfig, ManipulationDataset, make_balanced_sampler
from .engine import (
    aic_from_stats,
    collect_val_stats,
    memory_report,
    make_training_failure_capture,
    cosine_scheduler_with_warmup,
    seed_worker,
    set_seed,
    suppressed_by_gates,
    train_one_epoch,
    tune_thresholds,
)
from .index import build_index, describe_split, split_index
from .losses import SegmentationLoss
from .model import ModelEma, build_model, init_experts_from_single, init_roi_from_576
from .roi import (DUAL_ROI_POLICY, create_roi_coarse_payload, infer_native_roi_pair,
                  load_roi_coarse, roi_enabled, validate_roi_bundle,
                  _validate_pair_architecture, _validate_training_recipe)
from .sources import make_source


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True,
                   help="папка или локальный .zip с изображениями")
    p.add_argument("--mask-data", default=None,
                   help="источник масок, если он отличается от --data")
    p.add_argument("--index", required=True, help="официальный/подготовленный train.csv")
    p.add_argument("--out", default="runs/exp")

    p.add_argument("--encoder", default="timm-efficientnet-b4")
    p.add_argument("--encoder-weights", default="imagenet",
                   help="веса энкодера; 'none' отключает скачивание (для smoke)")
    p.add_argument("--encoder-normalization", action="store_true",
                   help="преобразовать legacy ImageNet input в нормализацию encoder weights перед stem")
    p.add_argument("--decoder", default="unet")
    p.add_argument("--decoder-channels", type=int, nargs="+", default=(256, 128, 64, 32, 16))
    p.add_argument("--no-forensic-stem", action="store_true")
    p.add_argument("--forensic-fusion", action="store_true",
                   help="single UNet: raw-RGB SRM/Bayar features fused into decoder instead of RGB stem")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--native-crop", action="store_true", help="train B384 on native crops; VAL uses frozen A448+B384")
    p.add_argument("--roi-coarse-checkpoint", default=None, help="completed A448 best EMA for cold B384 training")
    p.add_argument("--roi-warm-start", action="store_true",
                   help="initialize fixed A448/B384 ROI from the same completed576 EMA, resizing relative biases")

    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--encoder-lr-scale", type=float, default=1.,
                   help="множитель learning rate encoder; decoder/classifier/forensic сохраняют --lr")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--neg-fraction", type=float, default=0.3,
                   help="доля негативов в батче (в исходных данных всего 3%%)")
    p.add_argument("--no-src-negatives", action="store_true")
    p.add_argument("--preprocessed", action="store_true",
                   help="данные уже пересохранены единообразно: не пережимать src-негативы")
    p.add_argument("--src-negative-limit", type=int, default=None)
    p.add_argument("--val-ratio", type=float, default=0.06)

    p.add_argument("--cls-weight", type=float, default=0.5)
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--positive-only-dice", action="store_true",
                   help="усреднять Dice loss только по непустым GT; BCE/classification сохраняют негативы")
    p.add_argument("--v5-core-loss", action="store_true",
                   help="fixed positive BCE+Dice, .5 Lovasz, .1 negative-area hinge and .5 all-image cls BCE")
    p.add_argument("--bce-weight", type=float, default=1.0)
    p.add_argument("--focal", action="store_true")
    p.add_argument("--ema-decay", type=float, default=0.999)

    p.add_argument("--aug-preset", default="base",
                   choices=["base", "strong_freq", "cutout", "strong_geom"],
                   help="набор аугментаций обучения; валидация от него не зависит")
    p.add_argument("--stage2-aug-preset", default=None, choices=["lightfreq"],
                   help="заменить аугментации только stage2 train; требуется stage в manifest")
    p.add_argument("--channels-last", action="store_true",
                   help="раскладка NHWC: на свёрточных энкодерах даёт около +27%%")
    p.add_argument("--epoch-samples", type=int, default=None,
                   help="сколько примеров считать эпохой (по умолчанию весь train)")
    p.add_argument("--limit-train", type=int, default=None,
                   help="ограничить train (для smoke-запусков)")
    p.add_argument("--limit-val", type=int, default=None)
    p.add_argument("--hf-repo", default=None, help="куда выгружать чекпоинты")
    p.add_argument("--resume", default=None,
                   help="продолжить прогон с чекпоинта: веса, оптимизатор, номер эпохи")
    p.add_argument("--capture-training-failure", action="store_true",
                   help="save a materialized TRAIN batch if resumed gradient clipping fails; server only")
    p.add_argument("--init-from", default=None,
                   help="взять только веса и учить заново по новому расписанию")
    p.add_argument("--init-from-ema", action="store_true",
                   help="инициализировать single/MoE от EMA одиночного final checkpoint; проверить zero-step val")
    p.add_argument("--prepared-index", action="store_true",
                   help="готовый manifest со split; не пересчитывать разбиение")
    p.add_argument("--num-experts", type=int, choices=[1, 2], default=1)
    p.add_argument("--router-weight", type=float, default=0.2)
    p.add_argument("--native-val", action="store_true")
    p.add_argument("--keep-small-masks", action="store_true",
                   help="select epochs/thresholds using the frozen small-mask class gate on full native stage2 VAL")
    p.add_argument("--comet-project", default=None)
    p.add_argument("--comet-name", default=None)
    p.add_argument("--stage2-fraction", type=float, default=0.75)
    p.add_argument("--stage1-official-neg-fraction", type=float, default=None,
                   help="доля official stage1_neg среди stage1 train-негативов; source src_neg получает остаток")
    return p.parse_args()


def warmstart_validation(stats, index, baseline, keep_small_masks=False):
    """Check transferred predictions at the parent's thresholds before any training."""
    from dataclasses import replace
    selected = index["stage"].eq("stage2").to_numpy()
    final_stats = replace(stats, dice=stats.dice[selected], area=stats.area[selected],
                          label=stats.label[selected], cls_prob=stats.cls_prob[selected],
                          kind=stats.kind[selected] if stats.kind is not None else None)
    if set(final_stats.label) != {0, 1}:
        raise ValueError("warmstart validation requires stage2 positive and clean examples")
    ti = int(np.argmin(abs(stats.thresholds - baseline["threshold"])))
    if not np.isclose(stats.thresholds[ti], baseline["threshold"]):
        raise ValueError("parent threshold is outside the validation grid")
    metrics = aic_from_stats(final_stats, ti, baseline["cls_threshold"], baseline["min_area"], neg_kinds=None,
                             keep_small_masks=keep_small_masks)
    metrics["parent_aic"] = baseline["aic"]
    metrics["aic_delta"] = metrics["aic"] - baseline["aic"]
    if abs(metrics["aic_delta"]) > 0.01:
        raise ValueError(f"initial transferred model differs from its parent AIC: {metrics}")
    return metrics


def validate_encoder_lr_scale(scale: float) -> None:
    if not np.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("encoder_lr_scale must be finite and in (0, 1]")


def build_optimizer(model, lr: float, weight_decay: float, encoder_lr_scale: float = 1.):
    validate_encoder_lr_scale(encoder_lr_scale)
    if encoder_lr_scale == 1:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    encoder = [p for p in model.net.encoder.parameters() if p.requires_grad]
    encoder_ids = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
    if not encoder or not rest:
        raise ValueError("encoder_lr_scale requires trainable encoder and non-encoder parameter groups")
    return torch.optim.AdamW([{"params": rest, "lr": lr},
                              {"params": encoder, "lr": lr * encoder_lr_scale}],
                             lr=lr, weight_decay=weight_decay)


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_roi_coarse(model, payload, source_path):
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("ROI coarse model must remain eval and frozen")
    if any(not torch.equal(value.detach().cpu(), payload["model"][name])
           for name, value in model.state_dict().items()):
        raise RuntimeError("Frozen ROI coarse state changed during B training/validation")
    if source_path and _file_sha256(source_path) != payload["source_checkpoint_sha256"]:
        raise RuntimeError("Frozen ROI coarse source checkpoint changed during B training")


def main() -> None:
    args = parse_args()
    validate_encoder_lr_scale(args.encoder_lr_scale)
    if args.keep_small_masks and (not args.prepared_index or not args.native_val or args.limit_train
                                 or args.limit_val or args.native_crop or args.roi_warm_start):
        raise ValueError("--keep-small-masks requires full prepared/native validation without ROI or limits")
    if args.capture_training_failure and (not args.resume or not args.prepared_index or args.limit_train or args.limit_val):
        raise ValueError("--capture-training-failure requires full prepared-index resume without limits")
    if args.roi_warm_start:
        _validate_pair_architecture(vars(args), args.size, args.native_crop)
        if (args.encoder_weights.lower() != "none" or not args.prepared_index or not args.native_val
                or args.limit_train or args.limit_val or args.epochs != 6 or args.ema_decay <= 0
                or (args.size, args.native_crop) not in ((448, False), (384, True))):
            raise ValueError("ROI warm start requires fixed full prepared/native A448 or B384, six epochs, EMA and encoder-weights none")
        if (not args.resume and (not args.init_from or not args.init_from_ema)) or (args.resume and args.init_from):
            raise ValueError("ROI warm start requires --init-from P --init-from-ema; resume uses embedded provenance only")
    if args.roi_coarse_checkpoint and (not args.native_crop or args.resume):
        raise ValueError("--roi-coarse-checkpoint requires --native-crop; resume uses embedded A")
    if args.native_crop:
        if (not args.roi_coarse_checkpoint and not args.resume) or (args.init_from and not args.roi_warm_start):
            raise ValueError("Native ROI requires a coarse checkpoint or embedded-A resume, without --init-from")
        args.roi_policy = dict(DUAL_ROI_POLICY)
        roi_enabled(vars(args))
        if (not args.prepared_index or not args.native_val or args.limit_train or args.limit_val
                or args.epochs != 6 or args.ema_decay <= 0):
            raise ValueError("Trained ROI requires full prepared/native validation, six epochs and EMA")
    if args.init_from_ema and (not args.init_from or args.resume):
        raise ValueError("--init-from-ema requires --init-from without --resume")
    if args.stage1_official_neg_fraction is not None and not args.prepared_index:
        raise ValueError("--stage1-official-neg-fraction requires --prepared-index")
    set_seed(args.seed)

    # Воркеры загрузчика передают тензоры через разделяемую память. Стратегия по
    # умолчанию тратит по файловому дескриптору на тензор, а на узлах кластера
    # ulimit -n равен 1024 — дескрипторы заканчиваются и поток pin_memory падает
    # с "Pin memory thread exited unexpectedly". file_system такого лимита не имеет.
    torch.multiprocessing.set_sharing_strategy("file_system")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16 берём только на Ampere и новее. torch.cuda.is_bf16_supported() на V100
    # (sm_70) возвращает True, хотя тензорных ядер для bf16 там нет: расчёт идёт
    # эмуляцией, и backward замедляется в двадцать с лишним раз (5.8 с на шаг
    # против 0.2 с). Проверяем возможности карты напрямую.
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device == "cuda":
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU sm_{cap[0]}{cap[1]}, тип для autocast: "
              f"{'bfloat16' if use_bf16 else 'float16'}", flush=True)

    if args.prepared_index:
        index = pd.read_csv(args.index, keep_default_na=False)
        required = {"img_path", "mask_path", "label", "group", "split", "kind", "recompress", "source", "stage", "area_frac"}
        if not required.issubset(index.columns) or not set(index["split"]).issubset({"train", "val"}):
            raise ValueError("invalid final manifest schema/split")
        if not set(index["label"]).issubset({0, 1}) or not set(index["stage"]).issubset({"stage1", "stage2"}):
            raise ValueError("invalid final labels/stages: download and label the training masks first")
        if index.groupby("group")["split"].nunique().max() > 1:
            raise ValueError("train/validation group leakage")
        if index.groupby("img_path")["split"].nunique().max() > 1:
            raise ValueError("train/validation image leakage")
        # PS + stage1 versus FLUX; unknown clean images visit both experts during training.
        index["expert"] = np.where(index["label"] == 0, -1,
                                   index["source"].str.startswith("flux").astype(int))
        index.loc[index["mask_path"] == "", "mask_path"] = None
    else:
        index = build_index(args.index, use_src_negatives=not args.no_src_negatives,
                            src_negative_limit=args.src_negative_limit, seed=args.seed)
        if args.num_experts > 1:
            raise ValueError("routed training requires --prepared-index with source labels")
    if args.preprocessed:
        # Препроцессинг уже прогнал все кадры через одинаковый ресайз и кодек,
        # так что профиль сжатия выровнен. Дополнительное пережатие только
        # вернуло бы асимметрию: src-негативы получили бы лишний проход JPEG.
        index["recompress"] = 0

    if args.prepared_index:
        train_idx = index[index["split"] == "train"].reset_index(drop=True)
        val_idx = index[index["split"] == "val"].reset_index(drop=True)
    else:
        train_idx, val_idx = split_index(index, args.val_ratio, args.seed)
    if args.limit_train:
        train_idx = train_idx.sample(min(args.limit_train, len(train_idx)),
                                     random_state=args.seed).reset_index(drop=True)
    if args.limit_val:
        # Урезаем послойно: иначе при малом лимите негативы исчезнут целиком,
        # а без них FPR — половина метрики — не считается вовсе
        per_kind = max(1, args.limit_val // val_idx["kind"].nunique())
        val_idx = pd.concat([
            part.sample(min(len(part), per_kind), random_state=args.seed)
            for _, part in val_idx.groupby("kind")
        ]).reset_index(drop=True)
    print(describe_split(train_idx, val_idx), flush=True)
    if not len(train_idx) or not len(val_idx) or not (val_idx["label"] == 0).any():
        raise ValueError("train/validation must be nonempty, validation must contain clean images")
    split_hash = hashlib.sha256(Path(args.index).read_bytes()).hexdigest()
    (out_dir / "split.json").write_text(json.dumps({"manifest_sha256": split_hash,
        "train_rows": len(train_idx), "val_rows": len(val_idx)}, indent=2))
    experiment = None
    if args.comet_project:
        if not os.environ.get("COMET_API_KEY") or not os.environ.get("COMET_WORKSPACE"):
            raise RuntimeError("COMET_API_KEY and COMET_WORKSPACE required; load .env on the server")
        from comet_ml import Experiment, ExistingExperiment
        logging_options = dict(auto_metric_logging=False, auto_param_logging=False,
                               log_code=False, log_env_details=False, log_env_host=False)
        comet_path = out_dir / "comet.json"
        if args.resume and comet_path.is_file():
            previous_key = json.loads(comet_path.read_text())["key"]
            experiment = ExistingExperiment(previous_experiment=previous_key, **logging_options)
        else:
            experiment = Experiment(project_name=args.comet_project,
                                    workspace=os.environ["COMET_WORKSPACE"], **logging_options)
            experiment.set_name(args.comet_name or out_dir.name)
        experiment.log_parameters({**vars(args), "manifest_sha256": split_hash})
        experiment.log_asset(str(out_dir / "split.json"))
        for artifact in ("EDA_FINDINGS_STAGE2.md", "reports/stage1_eda.md", "reports/stage2_eda.md",
                         "reports/stage2_eda.json", "reports/stage2_samples.jpg", "reports/architecture_decision.md"):
            if Path(artifact).is_file():
                experiment.log_asset(artifact)
        (out_dir / "comet.json").write_text(json.dumps({"url": experiment.url,
                                                       "key": experiment.get_key()}))
    print(memory_report("после индекса"), flush=True)

    img_source = make_source(args.data)
    mask_source = make_source(args.mask_data) if args.mask_data else img_source

    train_ds = ManipulationDataset(
        train_idx, img_source, mask_source,
        DatasetConfig(size=args.size, train=True, aug_preset=args.aug_preset,
                      seed=args.seed, stage2_aug_preset=args.stage2_aug_preset, native_crop=args.native_crop),
    )
    val_ds = ManipulationDataset(
        val_idx, img_source, mask_source,
        DatasetConfig(size=args.size, train=False, seed=args.seed, native_crop=False),
    )

    sampler = make_balanced_sampler(train_idx, args.neg_fraction, args.seed,
                                    num_samples=args.epoch_samples,
                                    stage2_fraction=args.stage2_fraction if args.prepared_index else None,
                                    stage1_official_neg_fraction=args.stage1_official_neg_fraction)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        shuffle=sampler is None, num_workers=args.num_workers,
        pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = build_model(
        encoder=args.encoder, decoder=args.decoder,
        encoder_weights=(None if (args.native_crop and args.resume) or args.encoder_weights.lower() == "none"
                         else args.encoder_weights),
        use_forensic_stem=not args.no_forensic_stem,
        num_experts=args.num_experts,
        encoder_normalization=args.encoder_normalization,
        forensic_fusion=args.forensic_fusion,
        decoder_channels=tuple(args.decoder_channels),
        img_size=args.size if args.forensic_fusion else None,
    ).to(device)
    if args.channels_last:
        # NHWC заметно ускоряет свёрточные энкодеры в fp16 на тензорных ядрах
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEma(model, args.ema_decay) if args.ema_decay else None
    print(memory_report("после модели"), flush=True)

    criterion = SegmentationLoss(
        bce_weight=args.bce_weight, dice_weight=args.dice_weight,
        cls_weight=args.cls_weight, use_focal=args.focal,
        positive_only_dice=args.positive_only_dice,
        v5_core_loss=args.v5_core_loss,
    )
    optimizer = build_optimizer(model, args.lr, args.weight_decay, args.encoder_lr_scale)
    total_steps = len(train_loader) * args.epochs
    scheduler = cosine_scheduler_with_warmup(
        optimizer, total_steps, int(total_steps * args.warmup_ratio)
    )
    scaler = torch.amp.GradScaler(
        device, enabled=device == "cuda" and amp_dtype == torch.float16
    )

    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 3)
    if args.keep_small_masks:
        thresholds = np.unique(np.r_[thresholds, .975, .99, .995, .999])
    history = []
    best_aic = -1.0
    start_epoch = 1
    initialization = None
    roi_coarse = coarse_model = None

    # Продолжение прогона: веса, EMA и, если они есть в чекпоинте, состояние
    # оптимизатора и расписания. Старые чекпоинты их не содержат — тогда
    # обучение продолжается с нуля по расписанию, но с готовых весов.
    ckpt_path = args.resume or args.init_from
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        parent_keep_small = ckpt.get("args", {}).get("keep_small_masks", False)
        if type(parent_keep_small) is not bool or (args.resume and parent_keep_small != args.keep_small_masks):
            raise ValueError("Resume checkpoint uses different keep_small_masks; pass the matching training flag")
        if type(ckpt.get("args", {}).get("mean_experts", False)) is not bool or ckpt.get("args", {}).get("mean_experts", False):
            raise ValueError("mean_experts checkpoints are inference-only; training/resume is forbidden")
        if args.resume and ckpt.get("args", {}).get("roi_warm_start", False) != args.roi_warm_start:
            raise ValueError("Resume checkpoint uses different roi_warm_start; pass the matching training flag")
        roi_coarse = validate_roi_bundle(ckpt)
        if args.resume and ckpt.get("args", {}).get("roi_policy") is not None and roi_coarse is None:
            raise ValueError("Resume requires the self-contained trained ROI bundle")
        if args.init_from and (ckpt.get("args", {}).get("roi_policy") is not None or roi_coarse is not None):
            raise ValueError("ROI --init-from is unsupported; use the self-contained resume bundle")
        if args.resume and (ckpt.get("args", {}).get("native_crop", False) != args.native_crop
                            or (roi_coarse is not None) != args.native_crop):
            raise ValueError("Resume checkpoint uses different native_crop/joint ROI mode")
        if ckpt.get("args", {}).get("encoder_normalization", False) != args.encoder_normalization:
            raise ValueError("Checkpoint uses different encoder_normalization; pass the matching training flag")
        if ckpt.get("args", {}).get("forensic_fusion", False) != args.forensic_fusion:
            raise ValueError("Checkpoint uses different forensic_fusion; pass the matching training flag")
        if tuple(ckpt.get("args", {}).get("decoder_channels", (256, 128, 64, 32, 16))) != tuple(args.decoder_channels):
            raise ValueError("Checkpoint uses different decoder_channels; pass the matching training widths")
        if args.resume and ckpt.get("args", {}).get("positive_only_dice", False) != args.positive_only_dice:
            raise ValueError("Resume checkpoint uses different positive_only_dice; pass the matching training flag")
        if args.resume and ckpt.get("args", {}).get("v5_core_loss", False) != args.v5_core_loss:
            raise ValueError("Resume checkpoint uses different v5_core_loss; pass the matching training flag")
        if args.resume and ckpt.get("args", {}).get("encoder_lr_scale", 1.) != args.encoder_lr_scale:
            raise ValueError("Resume checkpoint uses different encoder_lr_scale; pass the matching training scale")
        if args.resume and ckpt.get("manifest_sha256", split_hash) != split_hash:
            raise ValueError("resume checkpoint belongs to a different training manifest/split")
        warm_start = (not args.resume and (args.init_from_ema or (args.num_experts == 2
                      and ckpt.get("args", {}).get("num_experts", 1) == 1)))
        if args.roi_warm_start and not args.resume:
            initialization = init_roi_from_576(model, ckpt, vars(args), split_hash,
                json.loads(Path(ckpt_path).with_name("history.json").read_text()))
            initialization = {**initialization, "parent_checkpoint_sha256": _file_sha256(ckpt_path),
                              "validation_semantics": "geometry_changed_no_parent_AIC_replay"}
            if ema is not None:
                ema.module.load_state_dict(model.state_dict())
        elif warm_start:
            if not args.prepared_index or not args.native_val:
                raise ValueError("EMA warm start requires fixed final manifest and native validation")
            source_state = init_experts_from_single(model, ckpt, vars(args), split_hash)
            if ema is not None:
                ema.module.load_state_dict(model.state_dict())
            digest = hashlib.sha256()
            with Path(ckpt_path).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            initialization = {"parent_checkpoint_sha256": digest.hexdigest(),
                              "parent_epoch": ckpt["epoch"], "source_state": source_state}
            if experiment is not None:
                experiment.log_parameters(initialization)
            initial_stats = collect_val_stats(ema.module if ema is not None else model,
                val_loader, device, np.array([ckpt["best"]["threshold"]]), amp_dtype, desc="initial transfer",
                kind=val_idx["kind"].to_numpy(), channels_last=args.channels_last, native_masks=True)
            initial_metrics = warmstart_validation(initial_stats, val_idx, ckpt["best"],
                                                   keep_small_masks=parent_keep_small)
            initial_path = out_dir / "initial.json"
            initial_path.write_text(json.dumps({**initialization, **initial_metrics}, indent=2))
            print(f"До обучения ({args.num_experts} heads): {initial_metrics}", flush=True)
            if experiment is not None:
                experiment.log_metrics({f"initial/{k}": v for k, v in initial_metrics.items()}, step=0)
                experiment.log_asset(str(initial_path))
        else:
            model.load_state_dict(ckpt["model"])
            if ema is not None and ckpt.get("ema"):
                ema.module.load_state_dict(ckpt["ema"])
        if args.roi_warm_start:
            if args.resume:
                initialization = ckpt.get("initialization")
            _validate_training_recipe(vars(args), initialization)
            initial_path = out_dir / "initial.json"
            initial_path.write_text(json.dumps(initialization, indent=2))
            if experiment is not None:
                experiment.log_parameters(initialization)
                experiment.log_asset(str(initial_path))
        print(f"загружены веса из {ckpt_path} (эпоха {ckpt.get('epoch', '?')})", flush=True)

        if args.resume:
            for key, obj in (("optimizer", optimizer), ("scheduler", scheduler),
                             ("scaler", scaler)):
                if ckpt.get(key) is not None:
                    obj.load_state_dict(ckpt[key])
                else:
                    print(f"в чекпоинте нет состояния {key}, начинаем его заново",
                          flush=True)
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            history = ckpt.get("history", []) or []
            best_aic = max((h.get("aic", -1.0) for h in history), default=-1.0)
            print(f"продолжаем с эпохи {start_epoch}, лучший AIC пока {best_aic:.4f}",
                  flush=True)

    if args.native_crop:
        if not args.resume:
            coarse_path = Path(args.roi_coarse_checkpoint)
            coarse_parent = torch.load(coarse_path, map_location="cpu", weights_only=False)
            roi_coarse = create_roi_coarse_payload(coarse_parent,
                json.loads(coarse_path.with_name("history.json").read_text()), _file_sha256(coarse_path))
            del coarse_parent
        validate_roi_bundle(dict(args=vars(args), manifest_sha256=split_hash, roi_coarse=roi_coarse,
                                 amp_dtype=str(amp_dtype).split(".")[-1], initialization=initialization))
        coarse_model = load_roi_coarse(roi_coarse, device)
        _check_roi_coarse(coarse_model, roi_coarse, args.roi_coarse_checkpoint)
        if experiment is not None:
            experiment.log_parameters(dict(validation_policy="joint A448+B384 native ROI",
                roi_coarse_source_sha256=roi_coarse["source_checkpoint_sha256"]))

    if start_epoch > args.epochs:
        print(f"нечего доучивать: start_epoch={start_epoch} > epochs={args.epochs}",
              flush=True)
        return

    failure_metadata = None
    if args.capture_training_failure:
        failure_metadata = dict(checkpoint_sha256=_file_sha256(args.resume), manifest_sha256=split_hash,
            model_args=ckpt["args"], amp_dtype=str(amp_dtype).split(".")[-1], fp32_batchnorm=False,
            case="production_resume", source_state="model", checkpoint_epoch=ckpt["epoch"],
            runtime_training_args=vars(args).copy())

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        capture_options = {}
        if failure_metadata is not None:
            capture_options["failure_capture"] = make_training_failure_capture(
                out_dir / "failure_capture.pth", train_idx, {**failure_metadata, "epoch": epoch}, device)
        losses = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, scaler, ema, amp_dtype,
            channels_last=args.channels_last,
            router_weight=args.router_weight,
            **capture_options,
        )

        eval_model = ema.module if ema is not None else model
        native_options = {}
        if coarse_model is not None:
            native_options["native_predict"] = lambda fine, rgb, dev, amp, nhwc: infer_native_roi_pair(
                coarse_model, fine, rgb, dev, amp, nhwc)
        stats = collect_val_stats(
            eval_model, val_loader, device, thresholds, amp_dtype,
            kind=val_idx["kind"].to_numpy(),
            channels_last=args.channels_last,
            native_masks=args.native_val,
            **native_options,
        )
        if args.prepared_index:
            # Choose thresholds/checkpoint only on final-stage held-out training data.
            selected = val_idx["stage"].eq("stage2").to_numpy()
            if not selected.any() or not (stats.label[selected] == 0).any():
                raise ValueError("final validation needs stage2 edits and held-out originals")
            from dataclasses import replace
            final_stats = replace(stats, dice=stats.dice[selected], area=stats.area[selected],
                                  label=stats.label[selected], cls_prob=stats.cls_prob[selected],
                                  kind=stats.kind[selected])
            best = tune_thresholds(final_stats, neg_kinds=None,
                                   cls_thresholds=np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99]),
                                   min_areas=np.array([0.0] if args.keep_small_masks else [0.0, 0.0001, 0.0005]),
                                   keep_small_masks=args.keep_small_masks)
            ti = int(np.argmin(abs(stats.thresholds - best["threshold"])))
            all_metrics = aic_from_stats(stats, ti, best["cls_threshold"], best["min_area"],
                                         keep_small_masks=args.keep_small_masks)
            best["fpr_stage1_neg"] = all_metrics.get("fpr_stage1_neg", float("nan"))
            kept = ~suppressed_by_gates(stats.cls_prob, stats.area[:, ti], best["cls_threshold"],
                                       best["min_area"], args.keep_small_masks)
            for source in sorted(val_idx["source"].unique()):
                positive = (val_idx["source"].eq(source).to_numpy() & (stats.label > 0.5))
                if positive.any():
                    best[f"dice_{source}"] = float((stats.dice[:, ti] * kept)[positive].mean())
            area = val_idx["area_frac"].to_numpy()
            for name, low, high in (("lt1pct", 0, 0.01), ("1to5pct", 0.01, 0.05), ("ge5pct", 0.05, 1.01)):
                positive = selected & (stats.label > 0.5) & (area >= low) & (area < high)
                if positive.any():
                    best[f"dice_{name}"] = float((stats.dice[:, ti] * kept)[positive].mean())
        else:
            best = tune_thresholds(stats)

        record = {"epoch": epoch, **losses, **best, **stats.extra, "seconds": round(time.time() - t0, 1)}
        if coarse_model is not None:
            _check_roi_coarse(coarse_model, roi_coarse, args.roi_coarse_checkpoint)
            record.update(joint_roi_aic=best["aic"], joint_roi_dice_pos=best["dice_pos"], joint_roi_fpr_neg=best["fpr_neg"])
        history.append(record)
        if experiment is not None:
            experiment.log_metrics(record, step=epoch, epoch=epoch)
            experiment.log_metric("learning_rate", optimizer.param_groups[0]["lr"], step=epoch)
            if args.encoder_lr_scale < 1:
                experiment.log_metric("encoder_learning_rate", optimizer.param_groups[1]["lr"], step=epoch)
        print(
            f"эпоха {epoch}/{args.epochs}  loss={losses['total']:.4f}  "
            f"AIC={best['aic']:.4f} (dice={best['dice_pos']:.4f} fpr={best['fpr_neg']:.4f} "
            f"fpr_s1={best.get('fpr_stage1_neg', float('nan')):.4f} "
            f"fpr_src={best.get('fpr_src_neg', float('nan')):.4f}) "
            f"порог={best['threshold']:.2f} cls={best['cls_threshold']:.2f} "
            f"area={best['min_area']:.3f}  {record['seconds']:.0f}с",
            flush=True,
        )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False))

        # Состояние оптимизатора и расписания нужно, чтобы прогон можно было
        # продолжить с той же точки, а не начинать разогрев и косинус заново
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.module.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "args": vars(args),
            "best": best,
            "manifest_sha256": split_hash,
            "amp_dtype": str(amp_dtype).split(".")[-1],
            "initialization": initialization,
        }
        if roi_coarse is not None:
            state["roi_coarse"] = roi_coarse
            validate_roi_bundle(state)
        torch.save(state, out_dir / "last.pth")
        if best["aic"] > best_aic:
            best_aic = best["aic"]
            torch.save(state, out_dir / "best.pth")
            (out_dir / "best.json").write_text(json.dumps(best, indent=2, ensure_ascii=False))

    print(f"лучший AIC на валидации: {best_aic:.4f}", flush=True)
    if experiment is not None:
        experiment.log_asset(str(out_dir / "history.json"))
        experiment.log_asset(str(out_dir / "best.json"))
        experiment.end()

    if args.hf_repo:
        _upload(out_dir, args.hf_repo)


def _upload(out_dir: Path, repo: str) -> None:
    """Выгрузить чекпоинты на HuggingFace, чтобы они пережили сессию Kaggle."""
    import os

    token = os.environ.get("HF_WRITE_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("HF_WRITE_TOKEN")
        except Exception:
            pass
    if not token:
        print("HF_WRITE_TOKEN не найден, выгрузка пропущена", flush=True)
        return

    # На вычислительных узлах кластера внешней сети нет, поэтому выгрузка может
    # не пройти. Веса к этому моменту уже лежат на диске, и ронять из-за этого
    # многочасовой прогон нельзя — сообщаем и выходим штатно.
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(out_dir), repo_id=repo,
                          path_in_repo=out_dir.name)
        print(f"чекпоинты выгружены в {repo}/{out_dir.name}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"выгрузка на HF не удалась ({type(exc).__name__}: {exc}). "
              f"Веса лежат в {out_dir}, отправьте их с логин-узла.", flush=True)


if __name__ == "__main__":
    main()
