"""Циклы обучения и валидации, подбор порогов под метрику AIC.

Валидация устроена так, чтобы порог бинаризации, порог классификационной головы и
подавление по площади подбирались точно и без повторного прогона сети. Для каждого
изображения и каждого порога из сетки сохраняются только Dice и площадь
предсказания — этого достаточно, чтобы пересчитать AIC для любой комбинации порогов.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from tqdm.auto import tqdm as _tqdm


def tqdm(*args, **kwargs):
    """tqdm, молчащий вне терминала — иначе логи Kaggle тонут в прогресс-баре."""
    import sys

    kwargs.setdefault("disable", not sys.stderr.isatty())
    kwargs.setdefault("mininterval", 5.0)
    return _tqdm(*args, **kwargs)


EPS = 1e-6
FPR_AREA_THRESHOLD = 0.01


def memory_report(tag: str = "") -> str:
    """Занятая память процесса и лимит контейнера.

    /proc/meminfo показывает память хоста, а процесс убивает cgroup по своему
    лимиту — на Kaggle он в разы меньше. Без этого числа причина SIGKILL
    выглядит загадочной.
    """
    rss = limit = None
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 2**20
                    break
    except OSError:
        pass

    for path in ("/sys/fs/cgroup/memory.max",
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                raw = f.read().strip()
            if raw != "max":
                value = int(raw) / 2**30
                # Отсутствующий лимит выглядит как гигантское число
                if value < 1e6:
                    limit = value
            break
        except OSError:
            continue

    parts = [tag] if tag else []
    if rss is not None:
        parts.append(f"RSS={rss:.1f} ГБ")
    parts.append(f"лимит cgroup={limit:.1f} ГБ" if limit else "лимит cgroup не задан")
    return "память: " + " ".join(parts)


def set_seed(seed: int) -> None:
    """Зафиксировать все источники случайности, влияющие на воспроизводимость."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    """Синхронизировать random/numpy с seed, назначенным DataLoader-воркеру."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    worker = torch.utils.data.get_worker_info()
    if worker is not None and hasattr(worker.dataset, "augs"):
        worker.dataset.augs.set_random_seed(worker_seed)


@contextmanager
def preserved_rng():
    """Diagnostics must not advance the subsequent training RNG sequence."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def forward_batch(model, batch: dict, device: str, channels_last: bool = False):
    """One input-routing contract for train, validation and inference."""
    def move(tensor):
        tensor = tensor.to(device, non_blocking=True)
        return tensor.to(memory_format=torch.channels_last) if channels_last else tensor

    images = move(batch["image"])
    if "forensic_image" in batch:
        return model(images, forensic_image=move(batch["forensic_image"]))
    return model(images)


@dataclass
class ValStats:
    """Посчитанные на валидации величины, из которых собирается AIC."""

    thresholds: np.ndarray
    dice: np.ndarray  # [n_images, n_thresholds]
    area: np.ndarray  # [n_images, n_thresholds]
    label: np.ndarray  # 1 — есть правка
    cls_prob: np.ndarray
    kind: np.ndarray | None = None  # источник примера, для FPR по подгруппам
    extra: dict = field(default_factory=dict)


@torch.no_grad()
def collect_val_stats(
    model,
    loader,
    device: str,
    thresholds: np.ndarray,
    amp_dtype=torch.float16,
    desc: str = "val",
    kind: np.ndarray | None = None,
    channels_last: bool = False,
) -> ValStats:
    """Один проход по валидации со сбором статистик по сетке порогов."""
    model.eval()
    dice_rows, area_rows, labels, cls_probs = [], [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype,
                            enabled=device.startswith("cuda")):
            mask_logits, cls_logits = forward_batch(model, batch, device, channels_last)
        probs = torch.sigmoid(mask_logits.float()).cpu().numpy()[:, 0]

        # Повторяем submission-путь буквально: resize вероятности в исходное
        # разрешение, затем threshold. Гистограмма даёт всю тонкую сетку
        # порогов без тензора [n_thresholds, H, W].
        batch_dice, batch_area = [], []
        quantization = 10_000
        threshold_bins = np.ceil(thresholds * quantization).astype(np.int64)
        for i, prob in enumerate(probs):
            h, w = int(batch["orig_h"][i]), int(batch["orig_w"][i])
            prob_full = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
            ds_index = int(batch["index"][i])
            gt = loader.dataset.load_native_mask(ds_index, (h, w))
            bins = np.floor(np.clip(prob_full, 0, 1) * quantization).astype(np.int32)
            total_hist = np.bincount(bins.ravel(), minlength=quantization + 1)
            pos_hist = np.bincount(bins[gt].ravel(), minlength=quantization + 1)
            pred_sum = np.cumsum(total_hist[::-1])[::-1][threshold_bins]
            inter = np.cumsum(pos_hist[::-1])[::-1][threshold_bins]
            gt_sum = int(gt.sum())
            batch_dice.append(2 * inter / (pred_sum + gt_sum + EPS))
            batch_area.append(pred_sum / (h * w))

        dice_rows.append(np.asarray(batch_dice))
        area_rows.append(np.asarray(batch_area))
        labels.append(batch["label"].numpy())
        if cls_logits is None:
            # Standalone MoE experts deliberately have no image-level head: the
            # external router owns the clean/fake decision.  Treat an expert as
            # always enabled when it is evaluated outside the assembled MoE.
            cls_probs.append(np.ones(mask_logits.shape[0], dtype=np.float32))
        else:
            cls_probs.append(torch.sigmoid(cls_logits.float().flatten()).cpu().numpy())

    return ValStats(
        thresholds=thresholds,
        dice=np.concatenate(dice_rows),
        area=np.concatenate(area_rows),
        label=np.concatenate(labels),
        cls_prob=np.concatenate(cls_probs),
        kind=kind,  # порядок совпадает: загрузчик валидации идёт без перемешивания
    )


def aic_from_stats(
    stats: ValStats,
    thr_idx: int,
    cls_thr: float,
    min_area: float,
    neg_kinds: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """AIC для конкретной комбинации порогов — без повторного прогона сети.

    ``neg_kinds`` ограничивает набор негативов, по которым считается FPR.
    Негативы из ``src/`` придуманы нами и по способу получения ближе к обучающей
    выборке, поэтому подбирать пороги честнее по одним ``stage1_neg``.
    """
    dice = stats.dice[:, thr_idx].copy()
    area = stats.area[:, thr_idx].copy()

    # Кадр признан чистым: маска обнуляется целиком
    suppressed = (stats.cls_prob < cls_thr) | (area < min_area)
    dice[suppressed] = 0.0
    area[suppressed] = 0.0

    is_pos = stats.label > 0.5
    false_alarm = area >= FPR_AREA_THRESHOLD

    neg_sel = ~is_pos
    if neg_kinds is not None and stats.kind is not None:
        neg_sel = neg_sel & np.isin(stats.kind, neg_kinds)

    dice_pos = float(dice[is_pos].mean()) if is_pos.any() else 0.0
    fpr_neg = float(false_alarm[neg_sel].mean()) if neg_sel.any() else 0.0
    spec = 1.0 - fpr_neg
    aic = 2 * dice_pos * spec / (dice_pos + spec) if (dice_pos + spec) > 0 else 0.0
    out = {"aic": aic, "dice_pos": dice_pos, "fpr_neg": fpr_neg}

    # FPR отдельно по видам негативов: stage1_neg — единственные «настоящие»,
    # src_neg получены нами и потому оптимистичны
    if stats.kind is not None:
        for kind in ("stage1_neg", "src_neg"):
            sel = (~is_pos) & (stats.kind == kind)
            if sel.any():
                out[f"fpr_{kind}"] = float(false_alarm[sel].mean())
        for kind in ("holdout_gen", "holdout_sib", "stage1_pos", "stage2_pos"):
            sel = is_pos & (stats.kind == kind)
            if sel.any():
                out[f"dice_{kind}"] = float(dice[sel].mean())
    return out


def tune_thresholds(
    stats: ValStats,
    cls_thresholds: np.ndarray | None = None,
    min_areas: np.ndarray | None = None,
    neg_kinds: tuple[str, ...] | None = ("stage1_neg",),
) -> dict:
    """Перебрать пороги и вернуть лучшую по AIC комбинацию.

    По умолчанию FPR считается только по негативам stage1 — это единственные
    кадры, размеченные организаторами, и потому лучший доступный аналог теста.
    """
    if cls_thresholds is None:
        cls_thresholds = np.round(np.arange(0.0, 0.801, 0.01), 3)
    if min_areas is None:
        min_areas = np.array([0.0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01])

    # Если разметки по видам нет, откатываемся на все негативы разом
    if stats.kind is None:
        neg_kinds = None

    best = {"aic": -1.0}
    for ti in range(len(stats.thresholds)):
        for ct in cls_thresholds:
            for ma in min_areas:
                r = aic_from_stats(stats, ti, float(ct), float(ma), neg_kinds)
                if r["aic"] > best["aic"]:
                    best = {
                        **r,
                        "threshold": float(stats.thresholds[ti]),
                        "cls_threshold": float(ct),
                        "min_area": float(ma),
                    }
    return best


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scheduler,
    device: str,
    scaler,
    ema=None,
    amp_dtype=torch.float16,
    grad_clip: float = 1.0,
    log_every: int = 20,
    channels_last: bool = False,
    ema_source=None,
    tracker=None,
    epoch: int = 0,
    global_step_start: int = 0,
    teacher=None,
    kd_weight: float = 0.0,
    shift_consistency_weight: float = 0.0,
    shift_consistency_halo: int = 16,
) -> dict[str, float]:
    """Одна эпоха обучения."""
    if not math.isfinite(shift_consistency_weight) or shift_consistency_weight < 0:
        raise ValueError("shift_consistency_weight must be finite and nonnegative")
    if type(shift_consistency_halo) is not int or shift_consistency_halo < 0:
        raise ValueError("shift_consistency_halo must be a nonnegative integer")
    if shift_consistency_weight and (teacher is not None or kd_weight):
        raise ValueError("shift consistency cannot be combined with teacher distillation")
    ema_source = ema_source if ema_source is not None else model
    model.train()
    paired_modes_frozen = False
    running: dict[str, float] = {}
    n = 0
    # Периодический вывод скорости печатается всегда: проверка isatty под SLURM
    # оказалась ненадёжной, и лог молчал часами, из-за чего идущее обучение было
    # неотличимо от зависшего. В терминале строки просто дублируют прогресс-бар.
    verbose = True
    n_steps = len(loader)
    t_start = time.time()
    # Разбивка времени по фазам: без неё нельзя отличить медленный загрузчик
    # от медленного шага оптимизации
    profile = os.environ.get("AIC_PROFILE") == "1"
    def _sync():
        if profile and device.startswith("cuda"):
            torch.cuda.synchronize()
    phase = {"data": 0.0, "fwd": 0.0, "bwd": 0.0, "opt": 0.0, "ema": 0.0}
    t_mark = time.time()
    pbar = tqdm(loader, desc="train", leave=False)
    for step, batch in enumerate(pbar):
        phase["data"] += time.time() - t_mark
        paired = "image_shift" in batch
        inputs = batch
        if shift_consistency_weight and not paired:
            raise ValueError("shift consistency requires paired crop batches")
        if paired:
            if teacher is not None or kd_weight or "forensic_image" in batch:
                raise ValueError("shift pairs cannot use a teacher or independent forensic input")
            if not {"mask_shift", "label_shift", "shift"}.issubset(batch):
                raise ValueError("incomplete paired crop batch")
            if not paired_modes_frozen:
                from timm.layers import DropPath

                for module in model.modules():
                    if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm,
                                           torch.nn.modules.dropout._DropoutNd, DropPath)):
                        module.eval()
                paired_modes_frozen = True
            inputs = {**batch, "image": torch.cat((batch["image"], batch["image_shift"])),
                      "mask": torch.cat((batch["mask"], batch["mask_shift"])),
                      "label": torch.cat((batch["label"], batch["label_shift"]))}
        masks = inputs["mask"].to(device, non_blocking=True)
        labels = inputs["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype,
                            enabled=device.startswith("cuda")):
            output = forward_batch(model, inputs, device, channels_last)
            mask_logits, cls_logits = output[:2]
            aux_logits = output[2] if len(output) > 2 else None
            edge_logits = output[3] if len(output) > 3 else None
            loss, parts = criterion(
                mask_logits, cls_logits, masks, labels, aux_logits, edge_logits
            )
            if paired and shift_consistency_weight:
                from .shift import shift_consistency_loss

                count = batch["image"].shape[0]
                consistency = shift_consistency_loss(mask_logits[:count], mask_logits[count:],
                                                     batch["shift"], shift_consistency_halo)
                loss = loss + shift_consistency_weight * consistency
                parts = {**parts, "shift_consistency": float(consistency.detach())}
            if teacher is not None and kd_weight > 0:
                # Distillation from a higher-resolution frozen teacher on the same augmented frame
                with torch.no_grad():
                    t_mask, t_cls = teacher(batch["teacher_image"].to(device, non_blocking=True)
                                            .contiguous(memory_format=torch.channels_last))
                    t_prob = torch.sigmoid(F.interpolate(t_mask.float(), size=mask_logits.shape[-2:],
                                                         mode="bilinear", align_corners=False))
                kd = (F.binary_cross_entropy_with_logits(mask_logits.float(), t_prob)
                      + F.binary_cross_entropy_with_logits(cls_logits.float().flatten(),
                                                           torch.sigmoid(t_cls.float().flatten())))
                loss = loss + kd_weight * kd
                parts = {**parts, "kd": float(kd.detach())}
            parts = {**parts, "total": float(loss.detach())}
            if paired and not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite paired training loss at epoch={epoch}, step={step}")
        _sync()
        phase["fwd"] += time.time() - t0

        t0 = time.time()
        scaler.scale(loss).backward()
        _sync()
        phase["bwd"] += time.time() - t0
        t0 = time.time()
        if grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        _sync()
        phase["opt"] += time.time() - t0
        t0 = time.time()
        if ema is not None:
            ema.update(ema_source)
        _sync()
        phase["ema"] += time.time() - t0

        t_mark = time.time()
        n += 1
        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + v
        if step % log_every == 0 or step == 3:
            elapsed = time.time() - t_start
            seen = (step + 1) * batch["image"].shape[0]
            pbar.set_postfix({k: f"{v/n:.4f}" for k, v in running.items()})
            if verbose and step:
                eta = elapsed / (step + 1) * (n_steps - step - 1)
                ph = "  ".join(f"{k}={v / (step + 1) * 1000:.0f}мс"
                                for k, v in phase.items())
                print(f"  шаг {step + 1}/{n_steps}  loss={running['total'] / n:.4f}  "
                      f"{seen / elapsed:.0f} изобр/с  осталось ~{eta / 60:.1f} мин  "
                      f"[{ph}]", flush=True)
            if tracker is not None:
                tracker.log_metrics(
                    {f"train/{key}": value / n for key, value in running.items()}
                    | {
                        "train/images_per_second": seen / max(elapsed, 1e-8),
                        "train/lr": optimizer.param_groups[0]["lr"],
                    },
                    step=global_step_start + step,
                    epoch=epoch,
                )

    return {k: v / max(n, 1) for k, v in running.items()}


def cosine_scheduler_with_warmup(
    optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.02,
    kind: str = "cosine",
    stable_ratio: float = 0.7,
):
    """Warmup + cosine/linear/constant/WSD расписание по шагам."""
    if kind not in {"cosine", "linear", "constant", "wsd"}:
        raise ValueError(f"неизвестное расписание LR: {kind}")

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        if kind == "constant":
            return 1.0
        if kind == "linear":
            return min_lr_ratio + (1 - min_lr_ratio) * (1 - progress)
        if kind == "wsd":
            if progress <= stable_ratio:
                return 1.0
            decay = (progress - stable_ratio) / max(1e-8, 1 - stable_ratio)
            return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (
                1 + math.cos(math.pi * decay)
            )
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
