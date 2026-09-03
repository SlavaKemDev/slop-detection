# Воспроизведение и аудит SOTA-модели (v5_soft_lovasz, AIC 0.93813)

В этом документе даны исчерпывающие ответы на все 7 технических вопросов по воспроизведению рекордного прогона **Job 4301731** (`v5_soft_lovasz`).

---

## 1. Расположение чекпоинтов на кластере ВШЭ

* **Итоговый лучший чекпоинт SOTA (Эпоха 2, AIC 0.93813):**
  ```text
  /scratch/ws/aaturevich-aic/runs/v5_soft_lovasz/best.pth
  ```
  *(Размер: 506 МБ, содержит: `model`, `ema`, `optimizer`, `scheduler`, `scaler`, `history`, `best`, `args`)*

* **Родительский чекпоинт (от которого стартовал файнтюнинг):**
  ```text
  /scratch/ws/aaturevich-aic/runs/v5_lovasz_576/best.pth
  ```
  *(Эпоха 4, базовый прогон с Lovasz-лоссом, AIC 0.93804)*

---

## 2. Логи, история и конфигурация обучения

В каталоге `reproduce/v5_soft_lovasz/` закоммичены оригинальные файлы прогона:
* `reproduce/v5_soft_lovasz/config.json` — полный срез всех аргументов CLI;
* `reproduce/v5_soft_lovasz/best.json` — оптимальные пороги и метрики;
* `reproduce/v5_soft_lovasz/history.json` — история по всем 3 эпохам:
  * **Эпоха 1:** `AIC = 0.93638`, `Dice = 0.88530`, `FPR = 0.00629`
  * **Эпоха 2:** **`AIC = 0.93813`**, **`Dice = 0.88545`**, **`FPR = 0.00252`** (пороги: `threshold=0.45`, `cls_threshold=0.80`, `min_area=0.0`)
  * **Эпоха 3:** `AIC = 0.93667`, `Dice = 0.88783`, `FPR = 0.00881`
* **Полный лог выполнения Job 4301731 на кластере:**
  ```text
  /scratch/ws/aaturevich-aic/logs/v5_soft_lovasz-4301731.out
  ```

---

## 3. Точная команда запуска Job 4301731

Скрипт был запущен на узле `cn-005` (Tesla V100 32GB) следующей точной командой:

```bash
srun --ntasks=1 --cpus-per-task=4 \
  /scratch/ws/aaturevich-aic/venv/bin/python -m aic.train \
  --data "/scratch/ws/aaturevich-aic/data_q98" \
  --mask-data "/scratch/ws/aaturevich-aic/data" \
  --index "/scratch/ws/aaturevich-aic/work/meta/train_full.csv" \
  --out "/scratch/ws/aaturevich-aic/runs/v5_soft_lovasz" \
  --encoder "tu-maxvit_tiny_tf_512.in1k" \
  --decoder "unet" \
  --decoder-channels 128 64 32 16 8 \
  --img-size 576 \
  --size 576 \
  --epochs 3 \
  --batch-size 10 \
  --lr 2e-5 \
  --lr-schedule "constant" \
  --encoder-lr-scale 0.5 \
  --warmup-ratio 0.0 \
  --lovasz-weight 0.5 \
  --soft-mask \
  --num-workers 4 \
  --epoch-samples 50000 \
  --channels-last \
  --aug-preset "base" \
  --init-from "/scratch/ws/aaturevich-aic/runs/v5_lovasz_576/best.pth" \
  --preprocessed
```

---

## 4. Как именно были подготовлены данные и маски

### Изображения (`data_q98`)
* Исходные кадры были смасштабированы до $576\times576$ через `cv2.INTER_AREA`.
* Пересжаты в JPEG с качеством 98 и цветовой субдискретизацией 4:4:4 (без потери цветности):
  ```python
  cv2.imencode('.jpg', img, [
      cv2.IMWRITE_JPEG_QUALITY, 98,
      cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
  ])
  ```

### Маски (Ключевой момент `--soft-mask`)
* **Маски НЕ бинаризовались заранее на диске!**
* Аргумент `--mask-data /scratch/ws/aaturevich-aic/data` указывал на каталог с **оригинальными сырыми PNG-масками высокого разрешения** (`stage1/train/mask/*.png`).
* Во время загрузки в `data.py` (при флаге `--soft-mask`):
  ```python
  mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
  # Значения остаются непрерывными полутонами в диапазоне [0.0, 1.0]!
  ```
  Это обеспечило честные субпиксельные полутона на границе склейки, давая непрерывный градиент для BCE и Lovasz.

---

## 5. Валидационная выборка и группы

* **Файл индекса:** `/scratch/ws/aaturevich-aic/work/meta/train_full.csv`
* **Разбиение:** функция `split_index` (`aic/index.py`), параметры: `val_ratio=0.06`, `seed=42`.
* **Групповая изоляция:** разбиение строится по компонентам связности графа (строки с одинаковой GT-маской или общим оригиналом `src` строго изолированы в train либо в val). Пересечение групп: `0`.
* **Состав валидации:**
  * Всего изображений: **9 451**
  * Позитивные: **6 158**
  * Негативы оригиналов `src_neg`: **2 498**
  * Настоящие негативы соревнования `stage1_neg`: **795**
* **Подбор порогов:** по правилам соревнования, FPR считается строго по `stage1_neg` (795 шт.), а `src_neg` используются только как регуляризатор в train.

---

## 6. Сабмит на Leaderboard

* Число `0.93813` — это результат на **полной соревновательной валидации stage1** (все 6 953 официальных кадра).
* Сабмит на лидерборд платформы для этого промежуточного чекпоинта не тратился: лимит платформы — всего 3 попытки в день. Попытки были зарезервированы для финальной модели после завершения турнира архитектур на $1024\times1024$.

---

## 7. Замеры FLOPs и Latency (Правила соревнования)

Замеры проводились официальным скриптом `torch.utils.flop_counter.FlopCounterMode`:

| Конфигурация | Разрешение | Декодер | GFLOPs | Лимит соревнования | Статус |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MaxViT-T (Стандартный UNet) | $576\times576$ | `(256, 128, 64, 32, 16)` | **119.1 GFLOPs** | 100.0 GFLOPs | ❌ **ДИСКВАЛИФИКАЦИЯ** |
| **MaxViT-T (Наше решение SOTA)** | **$576\times576$** | **`(128, 64, 32, 16, 8)`** | **`98.8 GFLOPs`** | **100.0 GFLOPs** | 🟢 **ПРОХОДИТ** |

* **Задержка (Latency):** на одной карте Tesla V100 инференс одного изображения $576\times576$ в FP16 занимает **$\approx 19$ мс** (при лимите турнира не более **50 мс** на изображение).
