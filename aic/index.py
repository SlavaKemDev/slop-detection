"""Сборка индекса примеров и разбиение на train/val без утечки.

Индекс объединяет три источника примеров:
  * positive из stage1 — изменённое изображение и его GT-маска;
  * negative из stage1 — 3 187 чистых кадров (их мало и они непредставительны);
  * negative из ``src/`` — 42 530 оригиналов, которые по определению чистые.

Последние обязательно перекодируются в JPEG quality=100: в ``src/`` лежат файлы
quality=95, а весь ``img/`` и test сохранены в quality=100. Без перекодирования
модель отличала бы чистые кадры по силе сжатия, а не по содержимому.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _read_table(path: str | Path) -> pd.DataFrame:
    """Прочитать индекс из parquet или csv по расширению файла."""
    path = Path(path)
    if path.suffix == ".csv":
        # low_memory=False: столбцы с пропусками иначе читаются по кускам
        # и получают смешанные типы
        return pd.read_csv(path, low_memory=False)
    return pd.read_parquet(path)


class _DisjointSet:
    """Система непересекающихся множеств для группировки связанных строк."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_groups(df: pd.DataFrame) -> pd.Series:
    """Группа = связная компонента по общему оригиналу или общей GT-маске.

    Одна маска переиспользуется до 5 раз (та же область, разные генераторы), а один
    оригинал даёт несколько правок. Если такие строки разойдутся по train и val,
    валидация будет оптимистичной.
    """
    ds = _DisjointSet()
    for i, row in enumerate(df.itertuples(index=False)):
        key = f"row:{i}"
        if isinstance(row.gt_path, str) and row.gt_path:
            ds.union(key, f"gt:{row.gt_path}")
        if isinstance(row.orgl_img_path, str) and row.orgl_img_path:
            ds.union(key, f"src:{row.orgl_img_path}")
        # Базовый идентификатор кадра из имени файла — связывает строки без orgl_img_path
        ds.union(key, f"base:{_base_id(row.chng_img_path)}")
    return pd.Series([ds.find(f"row:{i}") for i in range(len(df))], index=df.index)


def _base_id(path: str) -> str:
    """Идентификатор исходного кадра из имени файла (без хеш-префикса и суффиксов правки)."""
    stem = Path(path).stem
    tail = stem.split("_", 1)[1] if "_" in stem else stem
    for suffix in ("_inpainted", "_small", "_medium", "_large"):
        if suffix in tail:
            tail = tail.split(suffix)[0]
    return tail


def build_index(
    train_table: str | Path,
    use_src_negatives: bool = True,
    src_negative_limit: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Собрать обучающий индекс из подготовленного ``stage1/train.csv``.

    Таблица ``scripts/build_stage2_index.py`` приносит свои ``group``/``split``/``stage``:
    они переносятся как есть, а оригиналы stage2 не перекодируются (у них тот же JPEG,
    что у правок).
    """
    df = _read_table(train_table)
    df = df.reset_index(drop=True)
    if "group" not in df:
        df["group"] = assign_groups(df)
    stage = df["stage"] if "stage" in df else pd.Series("stage1", index=df.index)
    extra = [c for c in ("split", "stage") if c in df]

    stage1 = pd.DataFrame(
        {
            "img_path": df["chng_img_path"],
            "mask_path": df["gt_path"],
            "label": (~df["is_neg"]).astype(int),
            "group": df["group"],
            "kind": np.where(df["is_neg"], "stage1_neg", stage + "_pos"),
            # explicit rows may carry their own (e.g. mined hard negatives taken from stage1 src, q95 -> 100)
            "recompress": df["recompress"].fillna(0).astype(int) if "recompress" in df else 0,
            "area_frac": df["area_frac"],
            "source": df["source"],
            **{c: df[c] for c in extra},
        }
    )

    parts = [stage1]
    if use_src_negatives:
        # Каждый оригинал берём один раз, группу наследуем от строк, где он встречался,
        # иначе оригинал и его же отредактированная версия попадут в разные фолды.
        src = df[df["orgl_img_path"].notna()].drop_duplicates("orgl_img_path")
        if src_negative_limit is not None and len(src) > src_negative_limit:
            src = src.sample(src_negative_limit, random_state=seed)
        parts.append(
            pd.DataFrame(
                {
                    "img_path": src["orgl_img_path"],
                    "mask_path": None,
                    "label": 0,
                    "group": src["group"],
                    "kind": "src_neg",
                    # выровнять профиль сжатия src stage1 (q95) с img/ и test (q100)
                    "recompress": np.where(stage[src.index] == "stage1", 100, 0),
                    "area_frac": 0.0,
                    "source": src["source"],
                    **{c: src[c] for c in extra},
                }
            )
        )

    index = pd.concat(parts, ignore_index=True)
    return index


def split_index(
    index: pd.DataFrame,
    val_ratio: float = 0.06,
    seed: int = 42,
    stage1_neg_val_ratio: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разбиение по группам: все строки одной группы попадают в один фолд.

    Негативов stage1 всего 3 187, и только на них можно честно померить FPR —
    ``src``-негативы придуманы нами и разделяют с обучением тот же способ
    получения. При обычном разбиении в val попало бы менее 200 таких кадров,
    чего мало для половины метрики, поэтому группы с ними отбираются в val
    отдельной, более высокой долей.
    """
    rng = np.random.default_rng(seed)
    neg_groups = set(index.loc[index["kind"] == "stage1_neg", "group"].unique())
    all_groups = np.asarray(index["group"].unique(), dtype=object)

    with_neg = np.asarray([g for g in all_groups if g in neg_groups], dtype=object)
    without_neg = np.asarray([g for g in all_groups if g not in neg_groups], dtype=object)

    val_groups: set[str] = set()
    for pool, ratio in ((with_neg, stage1_neg_val_ratio), (without_neg, val_ratio)):
        if len(pool) == 0:
            continue
        order = rng.permutation(len(pool))
        n_val = max(1, int(len(pool) * ratio))
        val_groups.update(pool[order[:n_val]].tolist())

    is_val = index["group"].isin(val_groups)
    return index[~is_val].reset_index(drop=True), index[is_val].reset_index(drop=True)


def split_index_three_way(
    index: pd.DataFrame,
    val_ratio: float = 0.06,
    holdout_ratio: float = 0.06,
    seed: int = 42,
    stage1_neg_val_ratio: float = 0.20,
    stage1_neg_holdout_ratio: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Group-disjoint train/calibration/holdout split.

    ``calibration`` may be used for checkpoint and deployment-policy selection.
    ``holdout`` must remain untouched until every weight and threshold is frozen.
    Ratios are fractions of the original group pool, not of the remainder.
    """
    for name, value in (
        ("val_ratio", val_ratio),
        ("holdout_ratio", holdout_ratio),
        ("stage1_neg_val_ratio", stage1_neg_val_ratio),
        ("stage1_neg_holdout_ratio", stage1_neg_holdout_ratio),
    ):
        if not 0 <= value < 1:
            raise ValueError(f"{name} must be in [0, 1)")
    if val_ratio + holdout_ratio >= 1:
        raise ValueError("val_ratio + holdout_ratio must be below one")
    if stage1_neg_val_ratio + stage1_neg_holdout_ratio >= 1:
        raise ValueError("stage1 negative calibration + holdout ratios must be below one")

    rng = np.random.default_rng(seed)
    negative_groups = set(index.loc[index["kind"] == "stage1_neg", "group"].unique())
    all_groups = np.asarray(index["group"].unique(), dtype=object)
    pools = (
        (np.asarray([g for g in all_groups if g in negative_groups], dtype=object),
         stage1_neg_val_ratio, stage1_neg_holdout_ratio),
        (np.asarray([g for g in all_groups if g not in negative_groups], dtype=object),
         val_ratio, holdout_ratio),
    )

    calibration_groups: set[str] = set()
    holdout_groups: set[str] = set()
    for pool, calibration_ratio, final_ratio in pools:
        if len(pool) == 0:
            continue
        shuffled = pool[rng.permutation(len(pool))]
        n_calibration = max(1, int(len(pool) * calibration_ratio)) \
            if calibration_ratio > 0 else 0
        n_holdout = max(1, int(len(pool) * final_ratio)) if final_ratio > 0 else 0
        if n_calibration + n_holdout >= len(pool):
            raise ValueError("split ratios leave no training group in a stratum")
        holdout_groups.update(shuffled[:n_holdout].tolist())
        calibration_groups.update(
            shuffled[n_holdout:n_holdout + n_calibration].tolist()
        )

    is_calibration = index["group"].isin(calibration_groups)
    is_holdout = index["group"].isin(holdout_groups)
    train = index[~is_calibration & ~is_holdout].reset_index(drop=True)
    calibration = index[is_calibration].reset_index(drop=True)
    holdout = index[is_holdout].reset_index(drop=True)
    return train, calibration, holdout


def filter_train_groups(
    train: pd.DataFrame, requested_groups: list[str]
) -> pd.DataFrame:
    """Apply a persisted group manifest and fail closed on split drift."""

    requested = {str(group) for group in requested_groups if str(group)}
    available = set(train["group"].astype(str))
    unknown = sorted(requested - available)
    if unknown:
        raise ValueError(
            "unknown train groups in manifest: " + ", ".join(unknown[:5])
        )
    if not requested:
        raise ValueError("train group manifest is empty")
    return train[train["group"].astype(str).isin(requested)].reset_index(drop=True)


def split_by_generator(
    index: pd.DataFrame,
    holdout: list[str],
    val_ratio: float = 0.06,
    seed: int = 42,
    stage1_neg_val_ratio: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Убрать целые семейства генераторов в диагностическую валидацию.

    В val переносятся полные связанные группы, а соседние изображения знакомых
    генераторов маркируются отдельно. Разница ``holdout_gen``/``holdout_sib``
    отделяет перенос на новый метод от переноса на новую сцену.
    """
    keys = [key.lower() for key in holdout]
    positive = index["label"] == 1
    matches = index["img_path"].str.lower().apply(
        lambda path: any(key in path for key in keys)
    ) & positive
    holdout_groups = set(index.loc[matches, "group"].unique())
    if not holdout_groups:
        raise ValueError(f"в индексе не найдены генераторы: {holdout}")

    _, negative_val = split_index(
        index[~positive], val_ratio, seed, stage1_neg_val_ratio
    )
    validation_groups = holdout_groups | set(negative_val["group"].unique())
    is_validation = index["group"].isin(validation_groups)
    train = index[~is_validation].reset_index(drop=True)
    validation = index[is_validation].copy().reset_index(drop=True)

    val_positive = validation["label"] == 1
    in_holdout_group = validation["group"].isin(holdout_groups)
    direct_match = validation["img_path"].str.lower().apply(
        lambda path: any(key in path for key in keys)
    )
    validation.loc[val_positive & in_holdout_group & direct_match, "kind"] = "holdout_gen"
    validation.loc[val_positive & in_holdout_group & ~direct_match, "kind"] = "holdout_sib"
    return train, validation


def make_three_way_split(
    index: pd.DataFrame,
    *,
    val_ratio: float = 0.06,
    holdout_ratio: float = 0.06,
    seed: int = 42,
    stage1_neg_val_ratio: float = 0.20,
    stage1_neg_holdout_ratio: float = 0.20,
    holdout_generators: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create the one canonical split used by every MoE component."""
    if not holdout_generators:
        return split_index_three_way(
            index, val_ratio, holdout_ratio, seed,
            stage1_neg_val_ratio, stage1_neg_holdout_ratio,
        )
    remaining, holdout = split_by_generator(
        index, holdout_generators, holdout_ratio, seed,
        stage1_neg_holdout_ratio,
    )
    train, calibration = split_index(
        remaining, val_ratio, seed + 1, stage1_neg_val_ratio
    )
    return train, calibration, holdout


def describe_split(train: pd.DataFrame, val: pd.DataFrame) -> str:
    lines = []
    for name, part in (("train", train), ("val", val)):
        counts = part["kind"].value_counts().to_dict()
        lines.append(
            f"{name}: всего={len(part)} "
            f"positive={int((part['label'] == 1).sum())} "
            f"negative={int((part['label'] == 0).sum())} {counts}"
        )
    overlap = set(train["group"]) & set(val["group"])
    lines.append(f"пересечение групп: {len(overlap)}")
    return "\n".join(lines)


def describe_three_way_split(
    train: pd.DataFrame, calibration: pd.DataFrame, holdout: pd.DataFrame
) -> str:
    """Describe sizes and assert that no related group crosses a boundary."""
    lines = []
    parts = (("train", train), ("calibration", calibration), ("holdout", holdout))
    for name, part in parts:
        counts = part["kind"].value_counts().to_dict()
        lines.append(
            f"{name}: всего={len(part)} "
            f"positive={int((part['label'] == 1).sum())} "
            f"negative={int((part['label'] == 0).sum())} {counts}"
        )
    overlaps = {
        "train/calibration": set(train["group"]) & set(calibration["group"]),
        "train/holdout": set(train["group"]) & set(holdout["group"]),
        "calibration/holdout": set(calibration["group"]) & set(holdout["group"]),
    }
    lines.extend(f"пересечение {name}: {len(groups)}" for name, groups in overlaps.items())
    if any(overlaps.values()):
        raise ValueError("three-way split contains overlapping groups")
    return "\n".join(lines)


def filter_expert_training(
    index: pd.DataFrame,
    role: str,
    *,
    subtle_max_area: float = 0.12,
    obvious_min_area: float = 0.04,
) -> pd.DataFrame:
    """Select the train rows for one MoE expert while retaining all negatives.

    The overlap between 4% and 12% is intentional: routing close to the 8%
    boundary must not send an image to an expert that has never seen its scale.
    Validation is never filtered and therefore still measures full-distribution
    behaviour of each standalone expert.
    """
    if role == "general":
        return index.reset_index(drop=True)
    if role not in {"subtle", "obvious"}:
        raise ValueError(f"unknown expert role: {role}")
    if not 0 <= obvious_min_area < subtle_max_area <= 1:
        raise ValueError("expected 0 <= obvious_min_area < subtle_max_area <= 1")

    labels = pd.to_numeric(index["label"], errors="coerce").fillna(0).to_numpy()
    areas = pd.to_numeric(index["area_frac"], errors="coerce").fillna(0).to_numpy()
    negative = labels < 0.5
    if role == "subtle":
        selected = negative | ((labels >= 0.5) & (areas <= subtle_max_area))
    else:
        selected = negative | ((labels >= 0.5) & (areas >= obvious_min_area))
    return index.loc[selected].reset_index(drop=True)
