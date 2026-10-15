"""Датасет и аугментации для сегментации изменённых областей.

Аугментации подобраны с оглядкой на природу задачи: признак подделки живёт как в
семантике («объект выглядит дорисованным»), так и в мелких артефактах сжатия и
ресемплинга. Поэтому геометрия применяется свободно, а всё, что стирает
высокие частоты (блюр, шум, пересжатие), — умеренно и с невысокой вероятностью.

Отдельно решается проблема шортката: 82% train-негативов имеют сторону ровно 640,
а негативы из ``src/`` сохранены в quality=95 против quality=100 у остальных.
Поэтому ``src``-негативы перекодируются в q100, а к обучающей выборке применяется
случайное пересжатие — чтобы уровень компрессии перестал коррелировать с меткой.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass

# Albumentations иначе делает сетевой version-check при каждом запуске и шумит
# warning-ом в offline-окружении. На аугментации это не влияет.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .sources import DataSource

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def recompress(img: np.ndarray, quality: int) -> np.ndarray:
    """Пересохранить массив как JPEG заданного качества и декодировать обратно."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def build_train_augs(size: int, preset: str = "base", seed: int = 42) -> A.Compose:
    """Аугментации обучения.

    Пресеты нужны для A/B: лучший прогон переобучается (train loss падает, а
    валидационный Dice стоит), и это единственный рычаг, бьющий именно в это.
    Все варианты отличаются от ``base`` ровно одним аспектом, чтобы результат
    можно было приписать конкретному изменению.
    """
    geometric = [
        # Геометрия безопасна: признак подделки к ней инвариантен
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.15),
        A.RandomRotate90(p=0.3),
        A.Affine(
            translate_percent=(-0.08, 0.08), scale=(0.8, 1.2), rotate=(-15, 15),
            border_mode=cv2.BORDER_REFLECT_101, p=0.5,
        ),
    ]
    photometric = [
        A.RandomBrightnessContrast(0.2, 0.2, p=0.4),
        A.HueSaturationValue(10, 15, 10, p=0.2),
    ]
    # Разрушители высоких частот: без них модель цепляется за уровень сжатия
    # и размер кадра, с ними — вынуждена смотреть на содержимое
    frequency = [
        A.ImageCompression(quality_range=(55, 100), p=0.5),
        A.OneOf(
            [
                A.GaussianBlur(blur_limit=(3, 5)),
                A.GaussNoise(std_range=(0.02, 0.1)),
                A.Downscale(scale_range=(0.5, 0.9),
                            interpolation_pair={"downscale": cv2.INTER_AREA,
                                                "upscale": cv2.INTER_LINEAR}),
            ],
            p=0.3,
        ),
    ]

    if preset == "base":
        return A.Compose(geometric + photometric + frequency, seed=seed)

    if preset == "lightfreq":
        return A.Compose(geometric + photometric + [
            A.ImageCompression(quality_range=(85, 100), p=0.2),
        ], seed=seed)

    if preset == "strong_freq":
        # Бьём по компрессионному шорткату сильнее: шире диапазон качества
        # и чаще срабатывание. Риск — стереть сам форензический сигнал.
        return A.Compose(geometric + photometric + [
            A.ImageCompression(quality_range=(35, 100), p=0.8),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 7)),
                    A.GaussNoise(std_range=(0.02, 0.15)),
                    A.Downscale(scale_range=(0.4, 0.9),
                                interpolation_pair={"downscale": cv2.INTER_AREA,
                                                    "upscale": cv2.INTER_LINEAR}),
                ],
                p=0.5,
            ),
        ], seed=seed)

    if preset == "cutout":
        # Классическая мера против переобучения: часть кадра закрывается, и
        # модель не может опереться на один участок. Маска не трогается —
        # закрытая область остаётся размеченной как есть.
        return A.Compose(geometric + photometric + frequency + [
            A.CoarseDropout(
                num_holes_range=(1, 6),
                hole_height_range=(0.05, 0.15),
                hole_width_range=(0.05, 0.15),
                fill=0, p=0.4,
            ),
        ], seed=seed)

    if preset == "strong_geom":
        # Более широкая геометрия: масштаб и поворот сильнее, добавлено
        # упругое искажение сетки. Границы правок становятся разнообразнее.
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.25),
            A.RandomRotate90(p=0.5),
            A.Affine(
                translate_percent=(-0.12, 0.12), scale=(0.7, 1.4), rotate=(-30, 30),
                border_mode=cv2.BORDER_REFLECT_101, p=0.7,
            ),
            A.GridDistortion(num_steps=5, distort_limit=0.2,
                             border_mode=cv2.BORDER_REFLECT_101, p=0.2),
        ] + photometric + frequency, seed=seed)

    raise ValueError(f"неизвестный пресет аугментаций: {preset}")


def build_val_augs(size: int, seed: int = 42) -> A.Compose:
    """На валидации — только приведение к рабочему разрешению (делается отдельно)."""
    return A.Compose([], seed=seed)


@dataclass
class DatasetConfig:
    size: int = 512
    train: bool = True
    # Пресет аугментаций; влияет только на обучение, валидация не меняется
    aug_preset: str = "base"
    seed: int = 42
    stage2_aug_preset: str | None = None
    native_crop: bool = False

    def __post_init__(self):
        if self.native_crop and (not self.train or self.size != 384):
            raise ValueError("native_crop is restricted to training the fixed size384 fine model")


def native_training_crop(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aligned native384 crop: 80% GT-pixel focus when present, otherwise uniform."""
    h, w = img.shape[:2]
    crop_h, crop_w = min(h, 384), min(w, 384)
    if mask.shape != (h, w) or not crop_h or not crop_w:
        raise ValueError("native crop requires nonempty aligned RGB and GT")
    if mask.any() and np.random.random() < .8:
        ys, xs = np.nonzero(mask)
        pixel = np.random.randint(len(ys))
        top = int(np.clip(ys[pixel] - crop_h // 2 + np.random.randint(-128, 129), 0, h - crop_h))
        left = int(np.clip(xs[pixel] - crop_w // 2 + np.random.randint(-128, 129), 0, w - crop_w))
    else:
        top, left = np.random.randint(h - crop_h + 1), np.random.randint(w - crop_w + 1)
    return img[top:top+crop_h, left:left+crop_w], mask[top:top+crop_h, left:left+crop_w]


class ManipulationDataset(Dataset):
    """Пары «изображение — маска изменённой области».

    Negative-примеры не имеют файла маски: для них возвращается нулевая маска,
    а метка уровня изображения равна 0.
    """

    def __init__(
        self,
        index,
        img_source: DataSource,
        mask_source: DataSource | None = None,
        config: DatasetConfig | None = None,
    ):
        # Держим обычные списки и массивы, а не DataFrame: загрузчик форкает
        # процессы-воркеры, и pandas-объект копируется в каждый из них целиком.
        # Заодно уходит построение Series на каждый вызов __getitem__.
        self.img_paths: list[str] = index["img_path"].tolist()
        self.mask_paths: list[str | None] = [
            m if isinstance(m, str) else None for m in index["mask_path"]
        ]
        self.labels = index["label"].to_numpy(dtype=np.float32)
        self.recompress = index["recompress"].to_numpy(dtype=np.int16)
        self.experts = (index["expert"].to_numpy(dtype=np.int64)
                        if "expert" in index else np.full(len(index), -1, dtype=np.int64))

        self.img_source = img_source
        self.mask_source = mask_source or img_source
        self.cfg = config or DatasetConfig()
        self.augs = (build_train_augs(self.cfg.size, self.cfg.aug_preset, self.cfg.seed)
                     if self.cfg.train else build_val_augs(self.cfg.size, self.cfg.seed))
        self.stage2_augs = None
        if self.cfg.train and self.cfg.stage2_aug_preset:
            if "stage" not in index:
                raise ValueError("stage2 augmentation requires the manifest stage column")
            self.is_stage2 = index["stage"].eq("stage2").to_numpy()
            self.stage2_augs = build_train_augs(self.cfg.size, self.cfg.stage2_aug_preset, self.cfg.seed)
        self._n_failed = 0

    def __len__(self) -> int:
        return len(self.img_paths)

    def _load_image(self, idx: int) -> np.ndarray:
        raw = self.img_source.read(self.img_paths[idx])
        img = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        quality = int(self.recompress[idx])
        if quality:
            # Выравнивание профиля сжатия; иначе quality станет признаком метки
            img = recompress(img, quality)
        return img

    def _load_mask(self, idx: int, shape: tuple[int, int]) -> np.ndarray:
        path = self.mask_paths[idx]
        if path is None:
            return np.zeros(shape, dtype=np.uint8)
        raw = self.mask_source.read(path)
        m = np.asarray(Image.open(io.BytesIO(raw)))
        if m.ndim == 3:
            m = m[..., 0]
        return (m > 128).astype(np.uint8)

    def __getitem__(self, idx: int) -> dict:
        try:
            img = self._load_image(idx)
            native_hw = img.shape[:2]
            mask = self._load_mask(idx, img.shape[:2])
        except Exception as exc:  # noqa: BLE001
            if not self.cfg.train:
                raise RuntimeError(f"validation file unreadable: {self.img_paths[idx]}") from exc
            # Одиночные битые или недостающие файлы не должны ронять многочасовой
            # прогон: подставляем другой пример той же метки и сообщаем об этом.
            # Полное падение оправдано только если испорчены не единицы файлов.
            self._n_failed += 1
            if self._n_failed <= 10:
                print(f"пропуск {self.img_paths[idx]}: {type(exc).__name__}: {exc}",
                      flush=True)
            if self._n_failed > max(100, len(self) // 100):
                raise RuntimeError(
                    f"слишком много нечитаемых файлов ({self._n_failed}), "
                    f"данные повреждены"
                ) from exc
            same_label = np.flatnonzero(self.labels == self.labels[idx])
            fallback = int(np.random.choice(same_label))
            return self[fallback] if fallback != idx else self[(idx + 1) % len(self)]

        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        if self.cfg.native_crop:
            img, mask = native_training_crop(img, mask)

        size = self.cfg.size
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)

        if self.cfg.train:
            augs = self.stage2_augs if self.stage2_augs is not None and self.is_stage2[idx] else self.augs
            out = augs(image=img, mask=mask)
            img, mask = out["image"], out["mask"]

        # Ресайз/геометрия могут удалить крошечную правку; native validation сохраняет исходную метку.
        label = float(mask.any()) if self.cfg.train else float(self.labels[idx])
        expert = -1 if self.cfg.train and label == 0 else int(self.experts[idx])
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        sample = {
            "image": torch.from_numpy(x.transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(mask.astype(np.float32)).unsqueeze(0),
            "label": torch.tensor(label),
            "expert": torch.tensor(expert),
            "index": idx,
        }
        if not self.cfg.train:
            sample["native_hw"] = torch.tensor(native_hw, dtype=torch.int64)
        return sample


class TestDataset(Dataset):
    """Тестовые изображения: отдаём вместе с исходным размером для обратного ресайза."""

    def __init__(self, paths: list[str], source: DataSource, size: int = 512):
        self.paths = paths
        self.source = source
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.paths[idx]
        img = np.asarray(Image.open(io.BytesIO(self.source.read(path))).convert("RGB"))
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1).copy()),
            "path": path,
            "orig_h": h,
            "orig_w": w,
        }


def make_balanced_sampler(index, neg_fraction: float = 0.3, seed: int = 42,
                          num_samples: int | None = None, stage2_fraction: float | None = None,
                          stage1_official_neg_fraction: float | None = None):
    """Сэмплер, выводящий долю негативов в батче на заданный уровень.

    В stage1 негативов всего 3%, а метрика штрафует ложные срабатывания наравне
    с качеством сегментации, поэтому обучать на исходном балансе невыгодно.
    """
    labels = index["label"].values
    if stage1_official_neg_fraction is not None:
        if (stage2_fraction is None or not 0 < stage1_official_neg_fraction < 1
                or not {"stage", "kind"}.issubset(index.columns)):
            raise ValueError("official-negative balancing requires stage-balanced sampling, kind and a fraction in (0,1)")
        stage1_negative = index["stage"].eq("stage1").to_numpy() & (labels == 0)
        official = stage1_negative & index["kind"].eq("stage1_neg").to_numpy()
        source = stage1_negative & index["kind"].eq("src_neg").to_numpy()
        if not official.any() or not source.any():
            raise ValueError("missing stage1 negative subgroup: require official stage1_neg and source src_neg")
        if not np.array_equal(stage1_negative, official | source):
            raise ValueError("unknown stage1 negative kind: expected stage1_neg or src_neg")
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_neg == 0 or n_pos == 0:
        if stage1_official_neg_fraction is not None:
            raise ValueError("official-negative balancing requires positive and negative sampling strata")
        return None

    # Веса подобраны так, чтобы ожидаемая доля негативов равнялась neg_fraction
    w_pos = (1.0 - neg_fraction) / n_pos
    w_neg = neg_fraction / n_neg
    weights = np.where(labels == 1, w_pos, w_neg)
    if stage2_fraction is not None:
        if not 0 < stage2_fraction < 1 or "stage" not in index:
            raise ValueError("stage-balanced sampling requires stage and a fraction in (0,1)")
        stages = index["stage"].to_numpy()
        for stage, fraction in (("stage2", stage2_fraction), ("stage1", 1 - stage2_fraction)):
            for label, label_fraction in ((1, 1 - neg_fraction), (0, neg_fraction)):
                selected = (stages == stage) & (labels == label)
                if not selected.any():
                    raise ValueError(f"missing sampling stratum: {stage}, label={label}")
                weights[selected] = fraction * label_fraction / selected.sum()
    if stage1_official_neg_fraction is not None:
        mass = (1 - stage2_fraction) * neg_fraction
        weights[official] = mass * stage1_official_neg_fraction / official.sum()
        weights[source] = mass * (1 - stage1_official_neg_fraction) / source.sum()
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        # Размер эпохи можно сократить, чтобы чаще получать валидацию и
        # чекпоинты при ограниченном времени счёта
        num_samples=num_samples or len(index),
        replacement=True,
        generator=generator,
    )
