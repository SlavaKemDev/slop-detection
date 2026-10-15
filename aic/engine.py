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
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm as _tqdm


def tqdm(*args, **kwargs):
    """tqdm, молчащий вне терминала — иначе логи Kaggle тонут в прогресс-баре."""
    import sys

    kwargs.setdefault("disable", not sys.stderr.isatty())
    kwargs.setdefault("mininterval", 5.0)
    return _tqdm(*args, **kwargs)


EPS = 1e-6
FPR_AREA_THRESHOLD = 0.01


def make_training_failure_capture(path, train_index, metadata, device):
    """Capture a clipping failure before optimizer updates, retaining pre-forward buffers/RNG."""
    path = Path(path)
    partial = path.with_suffix(".partial")
    if path.exists() or partial.exists():
        raise FileExistsError("Preserve the existing materialized failure capture")

    def begin(model, batch, step):
        ids = batch["index"].tolist()
        if (not ids or any(type(i) is not int or not 0 <= i < len(train_index) for i in ids)
                or not train_index.iloc[ids].split.eq("train").all()):
            raise ValueError("Failure capture requires fixed TRAIN row indices")
        state_keys = model.state_dict().keys()
        buffers = {name: value.detach().cpu().clone() for name, value in model.named_buffers() if name in state_keys}
        rng = dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],
                   python=random.getstate(), numpy=np.random.get_state(),
                   cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
                   cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32)

        def save(error):
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            state.update(buffers)
            capture = dict(model=state, rng=rng,
                batch={name: value.detach().cpu().clone() for name, value in batch.items() if torch.is_tensor(value)},
                metadata={**metadata, "train_indices": ids, "img_path": train_index.iloc[ids].img_path.tolist(),
                          "step": step + 1, "failure_stage": "backward", "error": f"{type(error).__name__}: {error}",
                          "nonfinite": [name for name, value in model.named_parameters()
                                        if value.grad is not None and not torch.isfinite(value.grad).all()]})
            # Exclusive creation/publication preserves earlier evidence even if the destination appears concurrently.
            with partial.open("xb") as stream:
                torch.save(capture, stream)
            os.link(partial, path)
            partial.unlink()
            print(f"Training failure capture saved: {path}", flush=True)
        return save
    return begin


@torch.no_grad()
def clip_gradients(parameters, max_norm: float, *, error_if_nonfinite: bool = True) -> torch.Tensor:
    """Keep normal clipping exact; retry finite gradients with an overflowing norm in FP64."""
    if not error_if_nonfinite:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=False)
    parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    try:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
    except RuntimeError as error:
        if ("The total norm of order" not in str(error) or "is non-finite" not in str(error)):
            raise
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads or not all(torch.isfinite(grad).all() for grad in grads):
            raise
        device = grads[0].device
        norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(grad.detach(), dtype=torch.float64).to(device) for grad in grads
        ]))
        if not torch.isfinite(norm):
            raise
        # FP32 sum-of-squares can overflow although every gradient is finite.
        coefficient = torch.clamp(float(max_norm) / (norm + 1e-6), max=1.)
        for grad in grads:
            grad.mul_(coefficient.to(grad.device))
        return norm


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
        stage2_augs = getattr(worker.dataset, "stage2_augs", None)
        if stage2_augs is not None:
            stage2_augs.set_random_seed(worker_seed)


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
    native_masks: bool = False,
    native_predict=None,
) -> ValStats:
    """Один проход по валидации со сбором статистик по сетке порогов."""
    model.eval()
    if native_predict is not None and (not native_masks or getattr(model, "num_experts", 1) != 1):
        raise ValueError("native_predict requires native masks and one model expert")
    thr_t = torch.as_tensor(thresholds, device=device, dtype=torch.float32)

    dice_rows, area_rows, labels, cls_probs = [], [], [], []
    route_predictions, route_targets = [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        if native_predict is None:
            images = batch["image"].to(device, non_blocking=True)
            if channels_last:
                images = images.to(memory_format=torch.channels_last)
            masks = batch["mask"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype,
                                enabled=device.startswith("cuda")):
                if getattr(model, "num_experts", 1) > 1:
                    mask_logits, cls_logits, route_logits = model(images, return_router=True)
                    route_predictions.append(route_logits.argmax(1).cpu().numpy())
                    route_targets.append(batch["expert"].numpy())
                else:
                    mask_logits, cls_logits = model(images)
            probs = torch.sigmoid(mask_logits.float())

        if native_masks:
            import cv2
            ds = loader.dataset
            native_cls = []
            for j, idx in enumerate(batch["index"].tolist()):
                # Same resize-before-threshold as submission, including tiny native GT regions.
                if native_predict is None and "native_hw" in batch:
                    h, w = batch["native_hw"][j].tolist()
                else:
                    original = ds._load_image(idx)
                    h, w = original.shape[:2]
                mask = ds._load_mask(idx, (h, w)).astype(bool)
                if mask.shape != (h, w):
                    mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                if native_predict is None:
                    p = cv2.resize(probs[j, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    p, cls_probability = native_predict(model, original, device, amp_dtype, channels_last)
                    if (p.shape != (h, w) or p.dtype != np.float32 or not np.isfinite(p).all()
                            or not np.isfinite(cls_probability) or not 0 <= cls_probability <= 1):
                        raise ValueError("native_predict must return finite native FP32 probabilities and class probability")
                    native_cls.append(cls_probability)
                gt_sum = mask.sum()
                dice_row, area_row = [], []
                for threshold in thresholds:
                    pred = p >= threshold
                    pred_sum = pred.sum()
                    dice_row.append(2 * (pred & mask).sum() / (pred_sum + gt_sum + EPS))
                    area_row.append(pred_sum / mask.size)
                dice_rows.append(np.asarray([dice_row]))
                area_rows.append(np.asarray([area_row]))
            labels.append(batch["label"].numpy())
            cls_probs.append(torch.sigmoid(cls_logits.float().flatten()).cpu().numpy() if native_predict is None
                             else np.asarray(native_cls, dtype=np.float32))
            continue

        gt_bool = masks > 0.5
        gt_sum = gt_bool.sum(dim=(1, 2, 3)).float()  # [B]
        n_pixels = gt_bool.shape[2] * gt_bool.shape[3]

        # Идём по порогам циклом, а не строим тензор [n_thr, B, 1, H, W]:
        # при батче 96 и 512x512 он занял бы около 2 ГБ, и ещё столько же
        # ушло бы во временный результат умножения.
        inter = torch.empty(len(thr_t), gt_bool.shape[0], device=device)
        pred_sum = torch.empty_like(inter)
        for i, t in enumerate(thr_t):
            pred = probs >= t
            inter[i] = (pred & gt_bool).sum(dim=(1, 2, 3)).float()
            pred_sum[i] = pred.sum(dim=(1, 2, 3)).float()
        dice = (2 * inter) / (pred_sum + gt_sum.unsqueeze(0) + EPS)

        dice_rows.append(dice.t().cpu().numpy())
        area_rows.append((pred_sum / n_pixels).t().cpu().numpy())
        labels.append(batch["label"].numpy())
        cls_probs.append(torch.sigmoid(cls_logits.float().flatten()).cpu().numpy())

    route_metrics = {}
    if route_predictions:
        predicted, target = np.concatenate(route_predictions), np.concatenate(route_targets)
        known = target >= 0
        route_metrics["router_val_accuracy"] = float((predicted[known] == target[known]).mean()) if known.any() else 0.0
        for expert in range(model.num_experts):
            route_metrics[f"router_val_fraction_{expert}"] = float((predicted == expert).mean())
    return ValStats(
        thresholds=thresholds,
        dice=np.concatenate(dice_rows),
        area=np.concatenate(area_rows),
        label=np.concatenate(labels),
        cls_prob=np.concatenate(cls_probs),
        kind=kind,  # порядок совпадает: загрузчик валидации идёт без перемешивания
        extra=route_metrics,
    )


def suppressed_by_gates(cls_probability, area, cls_threshold, min_area, keep_small_masks=False):
    """Optionally preserve masks below the metric's false-alarm boundary despite the class gate."""
    if type(keep_small_masks) is not bool:
        raise ValueError("keep_small_masks must be a bool")
    class_suppressed = cls_probability < cls_threshold
    if keep_small_masks:
        class_suppressed = class_suppressed & (area >= FPR_AREA_THRESHOLD)
    return class_suppressed | (area < min_area)


def aic_from_stats(
    stats: ValStats,
    thr_idx: int,
    cls_thr: float,
    min_area: float,
    neg_kinds: tuple[str, ...] | None = None,
    keep_small_masks: bool = False,
) -> dict[str, float]:
    """AIC для конкретной комбинации порогов — без повторного прогона сети.

    ``neg_kinds`` ограничивает набор негативов, по которым считается FPR.
    Негативы из ``src/`` придуманы нами и по способу получения ближе к обучающей
    выборке, поэтому подбирать пороги честнее по одним ``stage1_neg``.
    """
    dice = stats.dice[:, thr_idx].copy()
    area = stats.area[:, thr_idx].copy()

    # Кадр признан чистым: маска обнуляется целиком
    suppressed = suppressed_by_gates(stats.cls_prob, area, cls_thr, min_area, keep_small_masks)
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
    return out


def tune_thresholds(
    stats: ValStats,
    cls_thresholds: np.ndarray | None = None,
    min_areas: np.ndarray | None = None,
    neg_kinds: tuple[str, ...] | None = ("stage1_neg",),
    keep_small_masks: bool = False,
) -> dict:
    """Перебрать пороги и вернуть лучшую по AIC комбинацию.

    По умолчанию FPR считается только по негативам stage1 — это единственные
    кадры, размеченные организаторами, и потому лучший доступный аналог теста.
    """
    if cls_thresholds is None:
        cls_thresholds = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    if min_areas is None:
        min_areas = np.array([0.0, 0.002, 0.005, 0.01])

    # Если разметки по видам нет, откатываемся на все негативы разом
    if stats.kind is None:
        neg_kinds = None

    best = {"aic": -1.0}
    for ti in range(len(stats.thresholds)):
        for ct in cls_thresholds:
            for ma in min_areas:
                r = aic_from_stats(stats, ti, float(ct), float(ma), neg_kinds,
                                   keep_small_masks=keep_small_masks)
                if r["aic"] > best["aic"]:
                    best = {
                        **r,
                        "threshold": float(stats.thresholds[ti]),
                        "cls_threshold": float(ct),
                        "min_area": float(ma),
                    }
    return best


def expert_mask_thresholds(best: dict, num_experts: int,
                           override: float | None = None) -> tuple[float, float] | None:
    """Read a frozen two-expert policy; a scalar override cannot replace it."""
    keys = ("threshold_expert0", "threshold_expert1")
    present = [key in best for key in keys]
    if not any(present):
        return None
    if not all(present):
        raise ValueError("Both threshold_expert0 and threshold_expert1 are required")
    if num_experts != 2:
        raise ValueError("Expert mask thresholds require num_experts=2")
    if override is not None:
        raise ValueError("A scalar threshold override cannot replace expert mask thresholds")
    values = [best[key] for key in keys]
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, float, np.integer, np.floating))
           or not 0 <= value <= 1 or not math.isfinite(value) for value in values):
        raise ValueError("Expert mask thresholds must be finite numbers in [0, 1]")
    return float(values[0]), float(values[1])


def tune_expert_thresholds(stats: ValStats, routes: np.ndarray,
                           cls_thresholds: np.ndarray | None = None,
                           min_areas: np.ndarray | None = None,
                           keep_small_masks: bool = False) -> dict:
    """Tune two mask thresholds using predicted RGB routes and shared gates."""
    routes = np.asarray(routes)
    if (routes.shape != (len(stats.label),)
            or not np.issubdtype(routes.dtype, np.integer)
            or not np.isin(routes, (0, 1)).all()):
        raise ValueError("routes must have shape (n_images,) with integer RGB predictions 0 or 1")
    best = {"aic": -1.0}
    for i, threshold0 in enumerate(stats.thresholds):
        for j, threshold1 in enumerate(stats.thresholds):
            selected = replace(stats, thresholds=np.array([threshold0]),
                dice=np.where(routes == 0, stats.dice[:, i], stats.dice[:, j])[:, None],
                area=np.where(routes == 0, stats.area[:, i], stats.area[:, j])[:, None])
            candidate = tune_thresholds(selected, cls_thresholds, min_areas, neg_kinds=None,
                                        keep_small_masks=keep_small_masks)
            if candidate["aic"] > best["aic"]:
                best = {**candidate, "threshold_expert0": float(threshold0),
                        "threshold_expert1": float(threshold1)}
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
    router_weight: float = 0.2,
    failure_capture=None,
) -> dict[str, float]:
    """Одна эпоха обучения."""
    model.train()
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
        images = batch["image"].to(device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        masks = batch["mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        capture = failure_capture(model, batch, step) if failure_capture is not None else None
        t0 = time.time()
        with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype,
                            enabled=device.startswith("cuda")):
            if getattr(model, "num_experts", 1) > 1:
                expert = batch["expert"].to(device)
                known = expert >= 0
                routes = torch.where(known, expert, torch.randint(model.num_experts, expert.shape, device=device))
                mask_logits, cls_logits, router_logits = model(images, expert_index=routes, return_router=True)
            else:
                mask_logits, cls_logits = model(images)
            loss, parts = criterion(mask_logits, cls_logits, masks, labels)
            if getattr(model, "num_experts", 1) > 1 and known.any():
                route_loss = F.cross_entropy(router_logits[known], expert[known])
                loss = loss + router_weight * route_loss
                parts["router_loss"] = route_loss.detach().item()
                parts["router_accuracy"] = (router_logits[known].argmax(1) == expert[known]).float().mean().item()
                parts["total"] = loss.detach().item()
        _sync()
        phase["fwd"] += time.time() - t0

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {step + 1}: {parts}")
        t0 = time.time()
        scaler.scale(loss).backward()
        _sync()
        phase["bwd"] += time.time() - t0
        t0 = time.time()
        if grad_clip:
            scaler.unscale_(optimizer)
            # FP16 GradScaler handles overflow by skipping the optimizer step itself.
            try:
                clip_gradients(model.parameters(), grad_clip, error_if_nonfinite=not scaler.is_enabled())
            except RuntimeError as error:
                if capture is not None:
                    try:
                        capture(error)
                    except Exception as capture_error:
                        error.add_note(f"Failure capture could not be saved: {type(capture_error).__name__}: {capture_error}")
                raise
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        _sync()
        phase["opt"] += time.time() - t0
        t0 = time.time()
        if ema is not None:
            ema.update(model)
        _sync()
        phase["ema"] += time.time() - t0

        t_mark = time.time()
        n += 1
        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + v
        if step % log_every == 0 or step == 3:
            pbar.set_postfix({k: f"{v/n:.4f}" for k, v in running.items()})
            if verbose and step:
                elapsed = time.time() - t_start
                seen = (step + 1) * images.shape[0]
                eta = elapsed / (step + 1) * (n_steps - step - 1)
                ph = "  ".join(f"{k}={v / (step + 1) * 1000:.0f}мс"
                                for k, v in phase.items())
                print(f"  шаг {step + 1}/{n_steps}  loss={running['total'] / n:.4f}  "
                      f"{seen / elapsed:.0f} изобр/с  осталось ~{eta / 60:.1f} мин  "
                      f"[{ph}]", flush=True)

    return {k: v / max(n, 1) for k, v in running.items()}


def cosine_scheduler_with_warmup(
    optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.02
):
    """Линейный разогрев и косинусное затухание — по шагам, а не по эпохам."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
