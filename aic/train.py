"""Точка входа обучения.

Запускается одинаково локально (данные читаются из удалённого zip по HTTP Range),
на Kaggle и на кластере — различается только аргумент ``--data``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import DatasetConfig, ManipulationDataset, make_balanced_sampler
from .engine import (
    collect_val_stats,
    memory_report,
    cosine_scheduler_with_warmup,
    set_seed,
    train_one_epoch,
    tune_thresholds,
)
from .index import (_read_table, build_index, describe_split, split_by_generator,
                    split_index)
from .losses import SegmentationLoss
from .model import ModelEma, build_model
from .sources import make_source


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True,
                   help="папка, .zip или hf:<архив> с изображениями")
    p.add_argument("--mask-data", default=None,
                   help="источник масок, если он отличается от --data")
    p.add_argument("--index", required=True, help="train_full.parquet")
    p.add_argument("--out", default="runs/exp")

    p.add_argument("--encoder", default="timm-efficientnet-b4")
    p.add_argument("--encoder-weights", default="imagenet",
                   help="веса энкодера; 'none' отключает скачивание (для smoke)")
    p.add_argument("--decoder", default="unet")
    p.add_argument("--no-forensic-stem", action="store_true")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--img-size", type=int, default=None,
                   help="пересобрать окна энкодера под этот вход (нужно MaxViT вне 512)")
    p.add_argument("--decoder-channels", type=int, nargs="+", default=None,
                   help="каналы декодера; облегчённый декодер освобождает FLOPs "
                        "под большее разрешение")
    p.add_argument("--init-relaxed", action="store_true",
                   help="грузить из --init-from только совпадающие по форме тензоры: "
                        "при смене разрешения таблицы относительных смещений и "
                        "веса декодера другой ширины не совпадут")

    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--lr-schedule", default="cosine",
                   choices=["cosine", "linear", "constant"],
                   help="расписание LR: для дообучения constant/linear не выбивают веса")
    p.add_argument("--encoder-lr-scale", type=float, default=1.0,
                   help="множитель шага для энкодера: он приходит обученным, "
                        "а декодер при смене разрешения собирается заново")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--neg-fraction", type=float, default=0.3,
                   help="доля негативов в батче (в исходных данных всего 3%)")
    p.add_argument("--no-src-negatives", action="store_true")
    p.add_argument("--small-boost", type=float, default=0.0,
                   help="показывать мелкие правки чаще: множитель (0.1/площадь)^boost. "
                        "Именно на них сосредоточена почти вся потеря Dice")
    p.add_argument("--preprocessed", action="store_true",
                   help="данные уже пересохранены единообразно: не пережимать src-негативы")
    p.add_argument("--src-negative-limit", type=int, default=None)
    p.add_argument("--val-ratio", type=float, default=0.06)
    p.add_argument("--holdout-generators", default=None,
                   help="через запятую: убрать эти семейства правок из обучения и "
                        "мерить перенос на них. Обычная val состоит из тех же "
                        "генераторов, что и train, и этот риск не видит")

    p.add_argument("--cls-weight", type=float, default=0.5)
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--bce-weight", type=float, default=1.0)
    p.add_argument("--focal", action="store_true")
    p.add_argument("--dice-pos-only", action="store_true",
                   help="считать Dice только по кадрам с непустой GT: на негативах "
                        "он требует обнулить микрошум ценой лосса 0.96 из 1.0")
    p.add_argument("--lovasz-weight", type=float, default=0.0,
                   help="вес расширения Ловаса; работает там, где Dice уже на плато")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--drop-path", type=float, default=0.0,
                   help="стохастическая глубина в энкодере (только tu-*); "
                        "штатное средство против переобучения трансформеров")
    p.add_argument("--soft-mask", action="store_true",
                   help="мягкая цель на границе: значения маски как есть плюс "
                        "усреднение по площади при уменьшении. Валидация не меняется")

    p.add_argument("--data-parallel", action="store_true",
                   help="НЕ РЕКОМЕНДУЕТСЯ: на V100 DataParallel оказался в 7 раз "
                        "медленнее одной карты (48 против 7 изобр/с) — он копирует "
                        "модель на каждом шаге. Выгоднее несколько независимых "
                        "однокарточных запусков")
    p.add_argument("--aug-preset", default="base",
                   choices=["base", "strong_freq", "cutout", "strong_geom"],
                   help="набор аугментаций обучения; валидация от него не зависит")
    p.add_argument("--channels-last", action="store_true",
                   help="раскладка NHWC: на свёрточных энкодерах даёт около +27%")
    p.add_argument("--epoch-samples", type=int, default=None,
                   help="сколько примеров считать эпохой (по умолчанию весь train)")
    p.add_argument("--limit-train", type=int, default=None,
                   help="ограничить train (для smoke-запусков)")
    p.add_argument("--limit-val", type=int, default=None)
    p.add_argument("--hf-repo", default=None, help="куда выгружать чекпоинты")
    p.add_argument("--resume", default=None,
                   help="продолжить прогон с чекпоинта: веса, оптимизатор, номер эпохи")
    p.add_argument("--nano-index", default=None,
                   help="csv с псевдо-размеченными парами nanobanana; "
                        "они добавляются только в train, валидация не меняется")
    p.add_argument("--init-from", default=None,
                   help="взять только веса и учить заново по новому расписанию")
    return p.parse_args()


def main() -> None:
    args = parse_args()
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

    index = build_index(
        args.index,
        use_src_negatives=not args.no_src_negatives,
        src_negative_limit=args.src_negative_limit,
        seed=args.seed,
    )
    if args.preprocessed:
        # Препроцессинг уже прогнал все кадры через одинаковый ресайз и кодек,
        # так что профиль сжатия выровнен. Дополнительное пережатие только
        # вернуло бы асимметрию: src-негативы получили бы лишний проход JPEG.
        index["recompress"] = 0

    if args.holdout_generators:
        keys = [k.strip() for k in args.holdout_generators.split(",") if k.strip()]
        train_idx, val_idx = split_by_generator(index, keys, args.val_ratio, args.seed)
        print(f"отложены генераторы: {keys}", flush=True)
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
    if args.nano_index:
        # nanobanana идёт исключительно в обучение: валидация должна остаться
        # сравнимой с прогонами без него, а псевдо-маски в ней измеряли бы
        # совпадение с нашей же разметкой, а не с настоящей
        nano = _read_table(args.nano_index)
        nano = nano.assign(group=[f"nano:{i}" for i in range(len(nano))],
                           recompress=0, source="nanobanana")
        keep = [c for c in train_idx.columns if c in nano.columns]
        train_idx = pd.concat([train_idx, nano[keep]], ignore_index=True)
        print(f"добавлено пар nanobanana: {len(nano)}", flush=True)

    print(describe_split(train_idx, val_idx), flush=True)
    print(memory_report("после индекса"), flush=True)

    img_source = make_source(args.data)
    mask_source = make_source(args.mask_data) if args.mask_data else img_source

    train_ds = ManipulationDataset(
        train_idx, img_source, mask_source,
        DatasetConfig(size=args.size, train=True, aug_preset=args.aug_preset,
                      soft_mask=args.soft_mask),
    )
    val_ds = ManipulationDataset(
        val_idx, img_source, mask_source,
        DatasetConfig(size=args.size, train=False),
    )

    sampler = make_balanced_sampler(train_idx, args.neg_fraction, args.seed,
                                    num_samples=args.epoch_samples,
                                    small_boost=args.small_boost)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        shuffle=sampler is None, num_workers=args.num_workers,
        pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = build_model(
        encoder=args.encoder, decoder=args.decoder,
        encoder_weights=(None if args.encoder_weights.lower() == "none" else args.encoder_weights),
        use_forensic_stem=not args.no_forensic_stem,
        drop_path_rate=args.drop_path,
        img_size=(args.img_size or (args.size if args.encoder.startswith("tu-") else None)),
        **({"decoder_channels": tuple(args.decoder_channels)}
           if args.decoder_channels else {}),
    ).to(device)
    if args.channels_last:
        # NHWC заметно ускоряет свёрточные энкодеры в fp16 на тензорных ядрах
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEma(model, args.ema_decay) if args.ema_decay else None
    print(memory_report("после модели"), flush=True)

    # DataParallel оборачивает модель только для прохода вперёд/назад: веса,
    # EMA и сохранение работают с исходным модулем, поэтому в чекпоинте
    # не появляется префикс "module." и его можно грузить где угодно
    use_dp = args.data_parallel and torch.cuda.device_count() > 1
    if use_dp:
        print(f"DataParallel на {torch.cuda.device_count()} GPU", flush=True)
    train_model = torch.nn.DataParallel(model) if use_dp else model

    criterion = SegmentationLoss(
        bce_weight=args.bce_weight, dice_weight=args.dice_weight,
        cls_weight=args.cls_weight, use_focal=args.focal,
        lovasz_weight=args.lovasz_weight,
        dice_pos_only=args.dice_pos_only,
    )
    # Разные шаги для энкодера и остального. При переносе на другое разрешение
    # энкодер приходит обученным (95% параметров), а декодер собирается заново,
    # и общий шаг обслуживает только одного из них: на прогоне v3_576 пик
    # 1.5e-4 разрушал перенесённый энкодер, и эпохи 2-5 ушли на восстановление
    # до уровня первой. Ниже энкодер учится медленно, декодер — быстро.
    if args.encoder_lr_scale != 1.0:
        enc, rest = [], []
        for name, p in model.named_parameters():
            (enc if name.startswith("net.encoder") else rest).append(p)
        groups = [{"params": enc, "lr": args.lr * args.encoder_lr_scale},
                  {"params": rest, "lr": args.lr}]
        print(f"шаг энкодера {args.lr * args.encoder_lr_scale:.2e} "
              f"({len(enc)} тензоров), остального {args.lr:.2e} ({len(rest)})", flush=True)
    else:
        groups = [{"params": list(model.parameters()), "lr": args.lr}]

    # fused-версия делает весь шаг одним ядром. На 622 тензорах обычная
    # реализация занимала 134-161 мс на шаг — примерно треть времени итерации,
    # больше, чем backward. Математика та же, меняется только раскладка ядер.
    optimizer = torch.optim.AdamW(groups, lr=args.lr,
                                  weight_decay=args.weight_decay,
                                  fused=(device == "cuda"))
    total_steps = len(train_loader) * args.epochs
    scheduler = cosine_scheduler_with_warmup(
        optimizer, total_steps, int(total_steps * args.warmup_ratio),
        kind=args.lr_schedule,
    )
    scaler = torch.amp.GradScaler(device, enabled=amp_dtype == torch.float16)

    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 3)
    history = []
    best_aic = -1.0
    start_epoch = 1

    # Продолжение прогона: веса, EMA и, если они есть в чекпоинте, состояние
    # оптимизатора и расписания. Старые чекпоинты их не содержат — тогда
    # обучение продолжается с нуля по расписанию, но с готовых весов.
    ckpt_path = args.resume or args.init_from
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        def _load(target, state):
            if not args.init_relaxed:
                target.load_state_dict(state)
                return
            # Перенос между разными разрешениями: таблицы относительных смещений
            # у MaxViT зависят от размера окна, а декодер другой ширины не
            # совпадает вовсе. Берём всё, что совпало по форме, остальное
            # остаётся инициализированным заново — и это печатается явно.
            own = target.state_dict()
            keep = {k: v for k, v in state.items()
                    if k in own and own[k].shape == v.shape}
            skipped = [k for k in own if k not in keep]
            target.load_state_dict(keep, strict=False)
            print(f"перенесено тензоров: {len(keep)}/{len(own)}; "
                  f"заново инициализировано: {len(skipped)}", flush=True)
            if skipped:
                print("  примеры пропущенных: " + ", ".join(skipped[:5]), flush=True)

        _load(model, ckpt["model"])
        if ema is not None and ckpt.get("ema"):
            _load(ema.module, ckpt["ema"])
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

    if start_epoch > args.epochs:
        print(f"нечего доучивать: start_epoch={start_epoch} > epochs={args.epochs}",
              flush=True)
        return

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        losses = train_one_epoch(
            train_model, train_loader, criterion, optimizer, scheduler,
            device, scaler, ema, amp_dtype, ema_source=model,
            channels_last=args.channels_last,
        )

        eval_model = ema.module if ema is not None else model
        if use_dp:
            eval_model = torch.nn.DataParallel(eval_model)
        stats = collect_val_stats(
            eval_model, val_loader, device, thresholds, amp_dtype,
            kind=val_idx["kind"].to_numpy(),
            channels_last=args.channels_last,
        )
        best = tune_thresholds(stats)

        record = {"epoch": epoch, **losses, **best, "seconds": round(time.time() - t0, 1)}
        history.append(record)
        print(
            f"эпоха {epoch}/{args.epochs}  loss={losses['total']:.4f}  "
            f"AIC={best['aic']:.4f} (dice={best['dice_pos']:.4f} fpr={best['fpr_neg']:.4f} "
            f"fpr_s1={best.get('fpr_stage1_neg', float('nan')):.4f} "
            + (f"dice_gen={best['dice_holdout_gen']:.4f} "
               f"dice_sib={best['dice_holdout_sib']:.4f} "
               if 'dice_holdout_gen' in best else "")
            + 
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
        }
        torch.save(state, out_dir / "last.pth")
        if best["aic"] > best_aic:
            best_aic = best["aic"]
            torch.save(state, out_dir / "best.pth")
            (out_dir / "best.json").write_text(json.dumps(best, indent=2, ensure_ascii=False))

    print(f"лучший AIC на валидации: {best_aic:.4f}", flush=True)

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
