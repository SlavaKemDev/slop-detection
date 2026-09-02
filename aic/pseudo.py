"""Псевдо-маски по паре «оригинал — отредактированное изображение».

В nanobanana лежат 20 тыс. пар без масок. Маску можно восстановить по разнице
пикселей: неизменённые области совпадают почти точно, а перерисованные — нет.
Параметры откалиброваны на строках stage1, где известны и оригинал, и GT-маска
(см. ``calibrate_on_stage1``), и дают Dice около 0.93 относительно настоящей GT.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

EPS = 1e-6


@dataclass
class PseudoMaskParams:
    """Параметры вывода маски из разницы изображений."""

    # Значения из calibrate_pseudo.py (n=400): медианный Dice 0.966 против GT,
    # 87% пар выше 0.9. Вариант с threshold=16 даёт чуть больший средний Dice,
    # но заметно худшие медиану и долю хороших пар.
    threshold: int = 12
    blur: int = 7
    close_kernel: int = 9
    # Мелкие компоненты — это шум пересжатия, а не правка
    min_component_frac: float = 0.005


def derive_mask(src: np.ndarray, chg: np.ndarray, params: PseudoMaskParams) -> np.ndarray:
    """Маска изменённой области по абсолютной разнице каналов."""
    if src.shape[:2] != chg.shape[:2]:
        chg = cv2.resize(chg, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)

    diff = np.abs(src.astype(np.int16) - chg.astype(np.int16)).max(axis=2).astype(np.uint8)
    if params.blur > 1:
        diff = cv2.GaussianBlur(diff, (params.blur, params.blur), 0)
    mask = (diff > params.threshold).astype(np.uint8)

    if params.close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.close_kernel,) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

    if params.min_component_frac > 0:
        mask = drop_small_components(mask, params.min_component_frac)
    return mask.astype(bool)


def drop_small_components(mask: np.ndarray, min_frac: float) -> np.ndarray:
    """Убрать компоненты связности мельче доли кадра."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask
    keep = np.zeros(n, dtype=bool)
    min_pixels = min_frac * mask.size
    for i in range(1, n):
        keep[i] = stats[i, cv2.CC_STAT_AREA] >= min_pixels
    return keep[labels].astype(np.uint8)


def is_usable(mask: np.ndarray, min_area: float = 0.005, max_area: float = 0.6) -> bool:
    """Годится ли пара для обучения.

    Слишком большая площадь означает, что редактор перерисовал кадр целиком —
    такая «маска» не несёт локализации. Слишком малая — что правка почти не
    отличается от исходника и разница тонет в шуме пересжатия.
    """
    area = float(mask.mean())
    return min_area <= area <= max_area


def dice(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * np.logical_and(a, b).sum() / (a.sum() + b.sum() + EPS)
