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
from dataclasses import dataclass

import albumentations as A
import cv2
import numpy as np
import pandas as pd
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


def build_train_augs(size: int, preset: str = "base") -> A.Compose:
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
        return A.Compose(geometric + photometric + frequency)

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
        ])

    if preset == "cutout":
        # Классическая мера против переобучения: часть кадра закрывается, и
        # модель не может опереться на один участок. Маска не трогается —
        # закрытая область остаётся размеченной как есть.
        return A.Compose(geometric + photometric + frequency + [
            A.CoarseDropout(
                num_holes_range=(1, 6),
                hole_height_range=(0.05, 0.15),
                hole_width_range=(0.05, 0.15),
                # Без fill_mask маска остаётся прежней под закрашенным прямоугольником,
                # и модель штрафуется за то, что не видит правку в чёрных пикселях
                fill=0, fill_mask=0, p=0.4,
            ),
        ])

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
        ] + photometric + frequency)

    raise ValueError(f"неизвестный пресет аугментаций: {preset}")


def build_val_augs(size: int) -> A.Compose:
    """На валидации — только приведение к рабочему разрешению (делается отдельно)."""
    return A.Compose([])


@dataclass
class DatasetConfig:
    size: int = 512
    train: bool = True
    # Пресет аугментаций; влияет только на обучение, валидация не меняется
    aug_preset: str = "base"
    # Пересжатие src-негативов в quality=100 выравнивает их с img/ и test
    normalize_negative_quality: int = 100
    # Мягкая маска: значения PNG берутся как есть (48% масок сглажены по краю),
    # а уменьшение идёт усреднением по площади вместо ближайшего соседа.
    # Обучающая цель на границе становится непрерывной, а не случайно
    # выбранным пикселем. На валидацию не влияет: там GT бинаризуется по 0.5.
    soft_mask: bool = False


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

        self.img_source = img_source
        self.mask_source = mask_source or img_source
        self.cfg = config or DatasetConfig()
        self.augs = (build_train_augs(self.cfg.size, self.cfg.aug_preset)
                     if self.cfg.train else build_val_augs(self.cfg.size))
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
        soft = self.cfg.train and self.cfg.soft_mask
        dtype = np.float32 if soft else np.uint8
        path = self.mask_paths[idx]
        if path is None:
            return np.zeros(shape, dtype=dtype)
        raw = self.mask_source.read(path)
        m = np.asarray(Image.open(io.BytesIO(raw)))
        if m.ndim == 3:
            m = m[..., 0]
        if soft:
            return m.astype(np.float32) / 255.0
        return (m > 128).astype(np.uint8)

    def __getitem__(self, idx: int) -> dict:
        try:
            img = self._load_image(idx)
            mask = self._load_mask(idx, img.shape[:2])
        except Exception as exc:  # noqa: BLE001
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

        # Маска обычно крупнее рабочего разрешения, поэтому ближайший сосед
        # выбирает на границе случайный пиксель. Усреднение по площади даёт
        # долю покрытия — то же самое, что делает эталонная метрика при
        # сравнении на нативном разрешении.
        m_interp = (cv2.INTER_AREA if (self.cfg.train and self.cfg.soft_mask)
                    else cv2.INTER_NEAREST)
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=m_interp)

        size = self.cfg.size
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (size, size), interpolation=m_interp)

        if self.cfg.train:
            out = self.augs(image=img, mask=mask)
            img, mask = out["image"], out["mask"]

        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(mask.astype(np.float32)).unsqueeze(0),
            "label": torch.tensor(float(self.labels[idx])),
            "index": idx,
        }


class TestDataset(Dataset):
    """Тестовые изображения: отдаём вместе с исходным размером для обратного ресайза."""

    def __init__(self, paths: list[str], source: DataSource, size: int = 512,
                 prep_size: int = 576):
        self.paths = paths
        self.source = source
        self.size = size
        # Обучающие шарды получены как PIL BICUBIC в 576, а затем cv2 LINEAR в
        # рабочий размер. Повторяем ту же цепочку: замер на 500 кадрах показал
        # +0.0047 Dice против одного cv2 LINEAR из оригинала — ядро ресайза
        # должно совпадать с тем, на котором модель училась.
        self.prep_size = prep_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.paths[idx]
        pil = Image.open(io.BytesIO(self.source.read(path))).convert("RGB")
        w, h = pil.size
        img = np.asarray(pil.resize((self.prep_size, self.prep_size), Image.BICUBIC))
        if self.size != self.prep_size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1).copy()),
            "path": path,
            "orig_h": h,
            "orig_w": w,
        }


def make_balanced_sampler(index, neg_fraction: float = 0.3, seed: int = 42,
                          num_samples: int | None = None,
                          small_boost: float = 0.0):
    """Сэмплер, выводящий долю негативов в батче на заданный уровень.

    В stage1 негативов всего 3%, а метрика штрафует ложные срабатывания наравне
    с качеством сегментации, поэтому обучать на исходном балансе невыгодно.

    ``small_boost`` дополнительно смещает выборку к мелким правкам. Разбор
    валидации показал, что почти вся потеря Dice сидит именно там: при площади
    правки до 3% кадра Dice равен 0.23–0.52 против 0.95 на крупных, и эти 11%
    примеров дают 39% всей потери. Метрика усредняет Dice по кадрам, то есть
    кадр с правкой в 1% весит столько же, сколько кадр с правкой в половину
    изображения, а обычный сэмплер показывает их одинаково редко.
    """
    labels = index["label"].values
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_neg == 0 or n_pos == 0:
        return None

    # Веса подобраны так, чтобы ожидаемая доля негативов равнялась neg_fraction
    w_pos = (1.0 - neg_fraction) / n_pos
    w_neg = neg_fraction / n_neg
    weights = np.where(labels == 1, w_pos, w_neg)

    if small_boost > 0 and "area_frac" in index:
        # Множитель (0.1 / area)^boost, ограниченный сверху: без ограничения
        # правки в доли процента выбирались бы почти всё время
        area = pd.to_numeric(index["area_frac"], errors="coerce").to_numpy(dtype=np.float64)
        area = np.where(np.isfinite(area) & (area > 0), area, 0.1)
        mult = np.clip((0.1 / area) ** small_boost, 1.0, 8.0)
        pos = labels == 1
        weights = weights.astype(np.float64)
        weights[pos] *= mult[pos]
        # Доля негативов не должна поехать из-за перевзвешивания позитивов
        weights[pos] *= (1.0 - neg_fraction) / weights[pos].sum()
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        # Размер эпохи можно сократить, чтобы чаще получать валидацию и
        # чекпоинты при ограниченном времени счёта
        num_samples=num_samples or len(index),
        replacement=True,
        generator=generator,
    )
