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
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from PIL import Image
from torch.utils.data import Dataset

from .sources import DataSource


def encoder_preprocessing(encoder: str) -> dict[str, object]:
    """Вернуть preprocessing, с которым обучались конкретные pretrained weights."""
    params = smp.encoders.get_preprocessing_params(encoder, pretrained="imagenet")
    interpolation = cv2.INTER_LINEAR
    if encoder.startswith("tu-"):
        import timm

        cfg = timm.get_pretrained_cfg(encoder.removeprefix("tu-"))
        interpolation = (cv2.INTER_CUBIC if cfg.interpolation == "bicubic"
                         else cv2.INTER_LINEAR)
    return {
        "mean": tuple(float(x) for x in params["mean"]),
        "std": tuple(float(x) for x in params["std"]),
        "interpolation": interpolation,
    }


def recompress(img: np.ndarray, quality: int) -> np.ndarray:
    """Пересохранить массив как JPEG заданного качества и декодировать обратно."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=quality, subsampling=0)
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
    if preset == "shift":
        return A.Compose(geometric[:3] + photometric + [
            A.ImageCompression(quality_range=(90, 100), p=0.25),
        ], seed=seed)
    strong_frequency = [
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
    mild_frequency = [
        A.ImageCompression(quality_range=(90, 100), p=0.25),
        A.OneOf(
            [
                A.GaussianBlur(blur_limit=(3, 3)),
                A.GaussNoise(std_range=(0.01, 0.035)),
                A.Downscale(scale_range=(0.8, 0.95),
                            interpolation_pair={"downscale": cv2.INTER_AREA,
                                                "upscale": cv2.INTER_LINEAR}),
            ],
            p=0.10,
        ),
    ]

    if preset == "base":
        return A.Compose(geometric + photometric + strong_frequency, seed=seed)

    if preset == "mild_freq":
        return A.Compose(geometric + photometric + mild_frequency, seed=seed)

    if preset == "no_freq":
        return A.Compose(geometric + photometric, seed=seed)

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
        return A.Compose(geometric + photometric + strong_frequency + [
            A.CoarseDropout(
                num_holes_range=(1, 6),
                hole_height_range=(0.05, 0.15),
                hole_width_range=(0.05, 0.15),
                fill=0, fill_mask=0, p=0.4,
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
        ] + photometric + strong_frequency, seed=seed)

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
    interpolation: int = cv2.INTER_LINEAR
    soft_mask: bool = False
    augmentation_size: int | None = None
    forensic_size: int | None = None
    # RGB view is input_scale*size (model pixel_unshuffle); the mask target stays at size
    input_scale: int = 1
    # train only: native-resolution input_size crops instead of a resized full frame (ROI refiner)
    native_crop: bool = False
    # Paired native crops: shared augmentation, then an integer offset in [-shift_max, shift_max].
    shift_max: int = 0
    # train only: extra RGB view for a distillation teacher at its own input size
    teacher_size: int | None = None
    # train only: probability of resampling any frame to a nearby non-aligned size + JPEG re-save
    resample_aug: float = 0.0
    # train only: probability of resampling any frame to longer side 1024 (as every stage2 test frame)
    # with a jittered shorter side + JPEG re-save; drawn before resample_aug, the two are exclusive
    fit1024: float = 0.0
    # train only: probability that a clean frame becomes a synthetic, generator-agnostic edit
    synth_prob: float = 0.0

    def __post_init__(self) -> None:
        if type(self.shift_max) is not int or not 0 <= self.shift_max <= 4:
            raise ValueError("shift_max must be an integer from 0 to 4")
        for name in ("size", "augmentation_size", "forensic_size", "input_scale", "teacher_size"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if self.augmentation_size is not None and self.augmentation_size < max(
                self.input_size, self.forensic_size or self.size, self.teacher_size or self.size):
            raise ValueError("augmentation_size cannot be smaller than any input view")
        if self.train and self.shift_max:
            if (not self.native_crop or self.input_scale != 1 or self.forensic_size is not None
                    or self.teacher_size is not None or self.resample_aug or self.fit1024):
                raise ValueError("shift pairs require native_crop, input_scale=1 and no teacher/forensic/resampling view")
            if self.aug_preset != "shift":
                raise ValueError("shift pairs require the lattice-preserving 'shift' augmentation preset")
            if self.augmentation_size is not None and self.augmentation_size < self.size + 2 * self.shift_max:
                raise ValueError("augmentation_size must fit both shifted native crops")

    @property
    def input_size(self) -> int:
        return self.size * self.input_scale

    @property
    def canvas_size(self) -> int:
        return self.augmentation_size or max(self.input_size, self.forensic_size or self.size,
                                             self.teacher_size or self.size)


def _random_region(h: int, w: int) -> np.ndarray:
    """Soft blob mask: rotated ellipse or random polygon, area log-uniform in 0.2%..10% of the frame."""
    area = np.exp(np.random.uniform(np.log(0.002), np.log(0.10))) * h * w
    hard = np.zeros((h, w), np.uint8)
    cy, cx = np.random.randint(h), np.random.randint(w)
    if np.random.random() < 0.5:
        ratio = np.random.uniform(0.4, 2.5)
        a = np.sqrt(area / np.pi * ratio)
        cv2.ellipse(hard, (int(cx), int(cy)), (max(2, int(a)), max(2, int(area / np.pi / max(a, 1)))),
                    float(np.random.uniform(0, 180)), 0, 360, 1, -1)
    else:
        r = np.sqrt(area / np.pi)
        angles = np.sort(np.random.uniform(0, 2 * np.pi, np.random.randint(5, 10)))
        radii = r * np.random.uniform(0.6, 1.4, len(angles))
        pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], 1).astype(np.int32)
        cv2.fillPoly(hard, [pts], 1)
    sigma = np.random.uniform(1.0, 4.0)
    return np.clip(cv2.GaussianBlur(hard.astype(np.float32), (0, 0), sigma) * 1.2, 0, 1)


def synthesize_edit(img: np.ndarray, soft: bool) -> tuple[np.ndarray, np.ndarray]:
    """Generator-agnostic manipulation of a clean frame (training data only).

    Region content is replaced by one of: classical inpainting (cv2.inpaint), copy-move from elsewhere
    in the same frame, or a self-blend (the region re-sampled, re-coloured and re-compressed); the
    result is alpha-blended through a feathered mask. Teaches seams/resampling inconsistencies that
    every editor leaves, instead of traces of the three stage2 generators only.
    """
    h, w = img.shape[:2]
    alpha = _random_region(h, w)
    if alpha.max() < 0.5:
        return img, np.zeros((h, w), np.float32 if soft else np.uint8)
    kind = np.random.randint(3)
    if kind == 0:
        fake = cv2.inpaint(img, (alpha > 0.05).astype(np.uint8), 5,
                           cv2.INPAINT_TELEA if np.random.random() < 0.5 else cv2.INPAINT_NS)
    elif kind == 1:
        dy, dx = np.random.randint(-h // 3, h // 3 + 1), np.random.randint(-w // 3, w // 3 + 1)
        fake = np.roll(img, (dy, dx), axis=(0, 1))
    else:
        s = np.random.uniform(0.5, 0.9)
        small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        fake = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        fake = fake * np.random.uniform(0.9, 1.1, 3) + np.random.uniform(-10, 10, 3)
        fake = recompress(np.clip(fake, 0, 255).astype(np.uint8), int(np.random.randint(70, 96)))
    a = alpha[..., None]
    out = np.clip(img.astype(np.float32) * (1 - a) + fake.astype(np.float32) * a, 0, 255).astype(np.uint8)
    out = recompress(out, 100)  # everything in stage2 is a q100 4:4:4 JPEG
    return out, (alpha if soft else (alpha > 0.5).astype(np.uint8))


def rgb_views(image: np.ndarray, size: int, forensic_size: int | None,
              interpolation: int) -> dict[str, torch.Tensor]:
    """Derive each input directly from one aligned source, never by upsampling RGB."""
    def tensor_at(target: int) -> torch.Tensor:
        resized = cv2.resize(image, (target, target), interpolation=interpolation)
        value = resized.astype(np.float32) / 255.0
        return torch.from_numpy(value.transpose(2, 0, 1).copy())

    result = {"image": tensor_at(size)}
    if forensic_size is not None:
        result["forensic_image"] = (result["image"] if forensic_size == size
                                     else tensor_at(forensic_size))
    return result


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
        self.augs = (build_train_augs(self.cfg.canvas_size, self.cfg.aug_preset, self.cfg.seed)
                     if self.cfg.train else build_val_augs(self.cfg.size, self.cfg.seed))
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
        r = np.random.random() if self.cfg.train else 1.0
        if r < self.cfg.fit1024 + self.cfg.resample_aug:
            # stage2 clean originals are all resized to multiples of 16, edits mostly are not, and test
            # frames all have their longer side at 1024 (train: ~75%): resample both classes and re-save,
            # so resize traces stop predicting the label
            h, w = img.shape[:2]
            if r < self.cfg.fit1024:
                s, jitter = 1024 / max(h, w), int(np.random.randint(-12, 13))
                nw, nh = ((1024, min(1024, round(h * s) + jitter)) if w >= h
                          else (min(1024, round(w * s) + jitter), 1024))
            else:
                dh, dw = np.random.randint(-12, 13, size=2)
                nw, nh = w + int(dw), h + int(dh)
            img = np.asarray(Image.fromarray(img).resize((max(64, nw), max(64, nh)), Image.BICUBIC))
            img = recompress(img, 100)
        return img

    def _load_mask(self, idx: int, shape: tuple[int, int]) -> np.ndarray:
        soft = self.cfg.train and self.cfg.soft_mask
        path = self.mask_paths[idx]
        if path is None:
            return np.zeros(shape, dtype=(np.float32 if soft else np.uint8))
        raw = self.mask_source.read(path)
        m = np.asarray(Image.open(io.BytesIO(raw)))
        if m.ndim == 3:
            m = m[..., 0]
        return m.astype(np.float32) / 255.0 if soft else (m > 128).astype(np.uint8)

    def __getitem__(self, idx: int) -> dict:
        try:
            img = self._load_image(idx)
            mask = self._load_mask(idx, img.shape[:2])
        except Exception as exc:  # noqa: BLE001
            if self.cfg.train and self.cfg.shift_max:
                raise RuntimeError(f"cannot read shift-pair image={self.img_paths[idx]} "
                                   f"mask={self.mask_paths[idx]}") from exc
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

        mask_interpolation = (cv2.INTER_AREA if self.cfg.train and self.cfg.soft_mask
                              else cv2.INTER_NEAREST)
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                              interpolation=mask_interpolation)

        orig_h, orig_w = img.shape[:2]
        size = self.cfg.size
        label = float(self.labels[idx])
        if self.cfg.train and label < 0.5 and np.random.random() < self.cfg.synth_prob:
            img, mask = synthesize_edit(img, soft=mask.dtype == np.float32)
            label = 1.0
        if self.cfg.train and self.cfg.shift_max:
            return self._shift_pair(img, mask, label > 0.5, idx, orig_h, orig_w)
        if self.cfg.train and self.cfg.native_crop:
            img, mask = self._native_crop(img, mask, self.cfg.input_size, label > 0.5, mask_interpolation)
            out = self.augs(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
            # a crop that misses the edit is clean content for this model
            label = float(mask.max() > 0.5)
        elif self.cfg.train:
            canvas = self.cfg.canvas_size
            img = cv2.resize(img, (canvas, canvas), interpolation=self.cfg.interpolation)
            mask = cv2.resize(mask, (canvas, canvas), interpolation=mask_interpolation)
            out = self.augs(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        mask = cv2.resize(mask, (size, size), interpolation=mask_interpolation)

        # Нормализация выполняется внутри модели. Так forensic-ветка видит
        # настоящий RGB [0, 1], а encoder — свою model-specific нормализацию.
        item = {
            **rgb_views(img, self.cfg.input_size, self.cfg.forensic_size, self.cfg.interpolation),
            "mask": torch.from_numpy(mask.astype(np.float32)).unsqueeze(0),
            "label": torch.tensor(label),
            "index": idx,
            "orig_h": orig_h,
            "orig_w": orig_w,
        }
        if self.cfg.train and self.cfg.teacher_size:
            item["teacher_image"] = rgb_views(img, self.cfg.teacher_size, None, self.cfg.interpolation)["image"]
        return item

    def _shift_pair(self, img, mask, positive, idx, orig_h, orig_w):
        size, margin = self.cfg.size, self.cfg.shift_max
        # Native training ignores the full-frame augmentation canvas; keep edit-centered crops local.
        canvas = size + 2 * margin
        h, w = img.shape[:2]
        bottom, right = max(0, canvas - h), max(0, canvas - w)
        if bottom or right:
            img = cv2.copyMakeBorder(img, 0, bottom, 0, right, cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(mask, 0, bottom, 0, right, cv2.BORDER_REFLECT_101)
        img, mask = self._native_crop(img, mask, canvas, positive, cv2.INTER_NEAREST)
        augmented = self.augs(image=img, mask=mask)
        img, mask = augmented["image"], augmented["mask"]
        span = 2 * margin + 1
        offset = np.random.randint(span * span - 1)
        # Skip the center cell so every pair actually differs in at least one axis.
        offset += offset >= span * span // 2
        dy, dx = offset // span - margin, offset % span - margin
        y, x = (canvas - size) // 2, (canvas - size) // 2

        def view(y0, x0):
            rgb = img[y0:y0 + size, x0:x0 + size].astype(np.float32) / 255.0
            target = mask[y0:y0 + size, x0:x0 + size].astype(np.float32)
            return (torch.from_numpy(rgb.transpose(2, 0, 1).copy()),
                    torch.from_numpy(target.copy()).unsqueeze(0), torch.tensor(float(target.max() > 0.5)))

        image, target, label = view(y, x)
        shifted_image, shifted_target, shifted_label = view(y + dy, x + dx)
        return dict(image=image, mask=target, label=label,
                    image_shift=shifted_image, mask_shift=shifted_target, label_shift=shifted_label,
                    shift=torch.tensor([dy, dx], dtype=torch.int64),
                    index=idx, orig_h=orig_h, orig_w=orig_w)

    def _native_crop(self, img: np.ndarray, mask: np.ndarray, crop: int, positive: bool,
                     mask_interpolation: int) -> tuple[np.ndarray, np.ndarray]:
        """Native-scale crop (ROI refiner): around a random edit pixel with jitter for 80% of
        positives, uniformly elsewhere; frames smaller than the crop are upscaled to fit."""
        h, w = img.shape[:2]
        if min(h, w) < crop:
            scale = crop / min(h, w)
            w, h = int(np.ceil(w * scale)), int(np.ceil(h * scale))
            img = cv2.resize(img, (w, h), interpolation=self.cfg.interpolation)
            mask = cv2.resize(mask, (w, h), interpolation=mask_interpolation)
        ys, xs = np.nonzero(mask > 0.5) if positive else ((), ())
        if len(ys) and np.random.random() < 0.8:
            k = np.random.randint(len(ys))
            jitter = np.random.randint(-crop // 3, crop // 3 + 1, size=2)
            cy, cx = ys[k] + jitter[0], xs[k] + jitter[1]
        else:
            cy, cx = np.random.randint(h), np.random.randint(w)
        y0 = int(np.clip(cy - crop // 2, 0, h - crop))
        x0 = int(np.clip(cx - crop // 2, 0, w - crop))
        return (np.ascontiguousarray(img[y0:y0 + crop, x0:x0 + crop]),
                np.ascontiguousarray(mask[y0:y0 + crop, x0:x0 + crop]))

    def load_native_mask(self, idx: int, shape: tuple[int, int]) -> np.ndarray:
        """GT в исходном размере для validation, идентичного test postprocessing."""
        mask = self._load_mask(idx, shape)
        # В исходном stage1 встречаются пары, где размеры файла GT и изображения
        # различаются. В __getitem__ такие маски уже приводятся к размеру кадра,
        # а нативный validation-путь раньше пропускал это выравнивание и падал
        # при boolean indexing. Повторяем здесь ту же nearest-интерполяцию.
        if mask.shape != shape:
            h, w = shape
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask.astype(bool)


class TestDataset(Dataset):
    """Тестовые изображения: отдаём вместе с исходным размером для обратного ресайза."""

    def __init__(self, paths: list[str], source: DataSource, size: int = 512,
                 interpolation: int = cv2.INTER_LINEAR, forensic_size: int | None = None):
        DatasetConfig(size=size, forensic_size=forensic_size, train=False)
        self.paths = paths
        self.source = source
        self.size = size
        self.interpolation = interpolation
        self.forensic_size = forensic_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.paths[idx]
        img = np.asarray(Image.open(io.BytesIO(self.source.read(path))).convert("RGB"))
        h, w = img.shape[:2]
        return {
            **rgb_views(img, self.size, self.forensic_size, self.interpolation),
            "path": path,
            "orig_h": h,
            "orig_w": w,
        }


class RouterDataset(Dataset):
    """Router data with mask-aware augmentation for a consistent area target."""

    def __init__(
        self,
        index,
        source: DataSource,
        mask_source: DataSource | None = None,
        *,
        size: int = 352,
        train: bool = True,
        augmentation_size: int | None = 1024,
        aug_preset: str = "mild_freq",
        seed: int = 42,
        interpolation: int = cv2.INTER_CUBIC,
    ):
        if size <= 0 or (augmentation_size is not None and augmentation_size < size):
            raise ValueError("router sizes must be positive and canvas >= input")
        self.paths = index["img_path"].tolist()
        self.mask_paths = [
            value if isinstance(value, str) else None for value in index["mask_path"]
        ]
        self.labels = index["label"].to_numpy(dtype=np.float32)
        self.areas = pd.to_numeric(
            index["area_frac"], errors="coerce"
        ).fillna(0).to_numpy(dtype=np.float32)
        self.recompress = index["recompress"].to_numpy(dtype=np.int16)
        self.official_negative = (
            index["kind"].to_numpy() == "stage1_neg"
            if "kind" in index else np.zeros(len(index), dtype=bool)
        )
        self.source = source
        self.mask_source = mask_source or source
        self.size = size
        self.train = train
        self.canvas_size = augmentation_size or size
        self.interpolation = interpolation
        self.augs = (build_train_augs(self.canvas_size, aug_preset, seed)
                     if train else build_val_augs(size, seed))
        self._n_failed = 0

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        try:
            raw = self.source.read(self.paths[idx])
            image = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
            quality = int(self.recompress[idx])
            if quality:
                image = recompress(image, quality)
            if self.train:
                mask_path = self.mask_paths[idx]
                if mask_path is None:
                    mask = np.zeros(image.shape[:2], dtype=np.uint8)
                else:
                    mask_raw = self.mask_source.read(mask_path)
                    mask = np.asarray(Image.open(io.BytesIO(mask_raw)))
                    if mask.ndim == 3:
                        mask = mask[..., 0]
                    if mask.shape != image.shape[:2]:
                        mask = cv2.resize(
                            mask, (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
        except (OSError, ValueError) as exc:
            # DataLoader cannot omit an item during collation. Return a marked
            # placeholder; train/validation loops remove it before inference.
            self._n_failed += 1
            if self._n_failed <= 10:
                print(f"пропуск {self.paths[idx]}: {type(exc).__name__}: {exc}",
                      flush=True)
            if self._n_failed > max(100, len(self) // 100):
                raise RuntimeError(
                    f"слишком много нечитаемых router-файлов ({self._n_failed}), "
                    f"данные повреждены"
                ) from exc
            return {
                "image": torch.zeros(3, self.size, self.size),
                "label": torch.tensor(float(self.labels[idx])),
                "area_frac": torch.tensor(float(self.areas[idx])),
                "index": idx,
                "official_negative": torch.tensor(bool(self.official_negative[idx])),
                "valid": torch.tensor(False),
            }
        if self.train:
            image = cv2.resize(
                image, (self.canvas_size, self.canvas_size), interpolation=self.interpolation
            )
            mask = cv2.resize(
                mask, (self.canvas_size, self.canvas_size), interpolation=cv2.INTER_NEAREST
            )
            transformed = self.augs(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]
            area_fraction = float((mask > 128).mean())
        else:
            area_fraction = float(self.areas[idx])
        tensor = rgb_views(image, self.size, None, self.interpolation)["image"]
        return {
            "image": tensor,
            "label": torch.tensor(float(self.labels[idx])),
            "area_frac": torch.tensor(area_fraction),
            "index": idx,
            "official_negative": torch.tensor(bool(self.official_negative[idx])),
            "valid": torch.tensor(True),
        }


def make_balanced_sampler(index, neg_fraction: float = 0.3, seed: int = 42,
                          num_samples: int | None = None,
                          small_boost: float = 0.0, stage2_fraction: float | None = None):
    """Сэмплер, выводящий долю негативов в батче на заданный уровень.

    В stage1 негативов всего 3%, а метрика штрафует ложные срабатывания наравне
    с качеством сегментации, поэтому обучать на исходном балансе невыгодно.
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
        area = pd.to_numeric(index["area_frac"], errors="coerce").to_numpy(np.float64)
        area = np.where(np.isfinite(area) & (area > 0), area, 0.1)
        multiplier = np.clip((0.1 / area) ** small_boost, 1.0, 8.0)
        positive = labels == 1
        weights = weights.astype(np.float64)
        weights[positive] *= multiplier[positive]
        weights[positive] *= (1.0 - neg_fraction) / weights[positive].sum()
    if stage2_fraction is not None and "stage" in index:
        # Внутри позитивов и внутри негативов stage2 получает ровно stage2_fraction массы
        weights = weights.astype(np.float64)
        is_s2 = index["stage"].to_numpy() == "stage2"
        for cls in (labels == 1, labels == 0):
            mass = weights[cls].sum()
            for part, share in ((cls & is_s2, stage2_fraction), (cls & ~is_s2, 1 - stage2_fraction)):
                if part.any():
                    weights[part] *= share * mass / weights[part].sum()
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        # Размер эпохи можно сократить, чтобы чаще получать валидацию и
        # чекпоинты при ограниченном времени счёта
        num_samples=num_samples or len(index),
        replacement=True,
        generator=generator,
    )
