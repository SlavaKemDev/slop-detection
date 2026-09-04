# Текущее лучшее решение

Дата актуализации: 2026-09-04.

## 1. Результат и статус

Решение объединяет сильные стороны веток `slava-fix1` и `tiom4eg-sota` в одну
модель MaxViT-T + UNet с дополнительными forensic-признаками и loss-функцией,
согласованной с AIC Score.

Лучший подтверждённый результат на hidden test:

- **AIC: 0.9412230411210415**;
- snapshot: эпоха 6 base-стадии;
- локальный AIC этого checkpoint: **0.9437612954**;
- предыдущий лучший hidden score: `0.9368861737`;
- абсолютный прирост: **+0.0043368674**.

Лучший локальный checkpoint на момент аудита — эпоха 7 base-стадии:

| Метрика | Значение |
|---|---:|
| AIC | 0.9446515406 |
| Dice positive | 0.9012433378 |
| FPR official negative | 0.0075471698 |
| mask threshold | 0.50 |
| classification threshold | 0.80 |
| minimum area | 0.0 |

Эпоха 7 и последующая Lovász fine-tune стадия не считаются подтверждённо лучше
эпохи 6, пока для них не получен отдельный hidden score. Стандартный
`base/best.pth` был обновлён после эпохи 7, поэтому это уже не точный snapshot
эпохи 6, отправленный на hidden test. Для полной воспроизводимости leaderboard
результата submitted checkpoint необходимо было архивировать отдельно.

## 2. Ограничения, вокруг которых построено решение

Метрика — гармоническое среднее двух величин:

- среднего Dice только по positive-изображениям;
- `1 - FPR` по negative-изображениям, где false positive возникает только если
  предсказанная маска занимает не менее 1% кадра.

Из этого следуют два ключевых решения:

1. positive требуют точной pixel-level сегментации;
2. negative не требуется занулять в каждом пикселе — достаточно удерживать
   ложную область ниже порога метрики и уметь распознавать чистый кадр.

Инференс обязан укладываться в **100 strict GFLOPs** и **50 ms на изображение**
на H100. Конкурсный test используется только для финального inference; обучение,
pseudo-labeling и calibration на нём запрещены.

## 3. Полный pipeline

```text
stage1 train -> PIL Bicubic 576 -> JPEG q98 4:4:4 cache
    + pristine src, обработанные той же цепочкой
    -> grouped split без связанных сцен между train/validation
    -> balanced sampler: 90% positive / 10% negative
    -> resize и mild augmentations
    -> MaxViT-T RGB encoder
       + параллельный SRM/Bayar forensic stream
    -> облегчённый UNet decoder
    -> mask head + image classifier
       + train-only auxiliary mask heads и edge head
    -> AIC-aware loss + EMA
    -> validation на q98-кэше 576 и подбор порогов
    -> один forward на test
    -> resize probability в исходный размер, gate, бинарный PNG
```

## 4. Данные, фактически использованные лучшим запуском

Важно различать два data pipeline:

- hidden score `0.941223` получен HSE-запуском из
  `/scratch/ws/aaturevich-aic/data_q98`;
- переносимый launcher из `configs/train_best.yaml` скачивает и читает
  оригинальные изображения из `data/raw`.

Архитектура и параметры обучения у них совпадают, но pixel preprocessing и
validation path не идентичны. Поэтому чистый online-запуск текущего YAML нельзя
называть точным воспроизведением указанного hidden score.

### 4.1. Какие примеры используются

Индекс строится из трёх типов данных:

- `stage1_pos`: изменённые `img` с непустой GT-маской;
- `stage1_neg`: официальные чистые `img` с пустой GT-маской;
- `src_neg`: уникальные оригиналы из `src`, добавленные как чистые кадры.

Для scored HSE-run изображения `img` и `src` были заранее прочитаны из
официального архива, приведены к 576×576 через PIL Bicubic и сохранены как JPEG
quality 98 с `subsampling=0`, то есть 4:4:4. Маски не перекодировались и читаются
из отдельного каталога `/scratch/ws/aaturevich-aic/data`.

После этого loader дополнительно перекодирует только `src_neg` в JPEG q100,
поскольку такое правило задано в `build_index`. Следовательно, фактические
negative `src` проходят цепочку q98 -> q100, а `stage1_pos/stage1_neg` остаются
q98. Это известная асимметрия scored recipe, а не полностью решённый codec
control.

### 4.2. Защита от leakage

Строки объединяются в одну группу, если у них совпадает хотя бы одно из:

- путь исходного изображения;
- путь GT-маски;
- базовый идентификатор сцены из имени файла.

Все элементы группы целиком попадают либо в train, либо в validation. Это важно,
потому что одна маска и одна исходная сцена могут встречаться у нескольких
генераторов.

Обычные группы уходят в validation с долей `0.06`. Группы с official
`stage1_neg` отбираются с долей `0.25`, чтобы FPR оценивался не по нескольким
десяткам кадров. Для выбора checkpoint FPR считается только по official
`stage1_neg`; `src_neg` логируются отдельно.

Фактический split лучшего запуска содержит 6 158 positive, 795 official
negative и 2 498 `src_neg` в validation; пересечение train/validation групп
равно нулю.

### 4.3. Sampling

Каждая эпоха содержит 50 000 выборок с возвращением:

- 90% positive;
- 10% negative;
- batch size 12;
- 8 DataLoader workers.

Sampler фиксирован seed `42`. Поддержка усиления маленьких масок в коде есть,
но в текущем лучшем рецепте `small_boost=0.0`.

## 5. Preprocessing и аугментации

В scored HSE-run изображение уже лежит в q98-кэше как 576×576, поэтому
`cv2.resize(..., 576)` в Dataset фактически не меняет его размер. Dataset
возвращает raw RGB в диапазоне `[0, 1]`. Нормализация ImageNet выполняется
внутри модели, чтобы:

- MaxViT получал ожидаемые pretrained mean/std;
- forensic stream видел ненормализованные пиксели.

При обучении сохраняются мягкие значения GT `mask / 255`. Нативная PNG-маска
масштабируется к 576×576 через area interpolation, поэтому антиалиасные полутона
границы не пропадают до loss. На validation GT бинаризуется и через nearest
resize приводится к 576×576 — размеру q98-изображения.

В переносимом online pipeline изображения читаются в исходном разрешении и один
раз приводятся к 576×576 через model-specific bicubic interpolation. Его
validation действительно возвращает probability map к исходным `H×W`, однако
это не тот data path, на котором получен текущий hidden score.

Текущий `mild_freq` preset:

- horizontal flip `p=0.5`;
- vertical flip `p=0.15`;
- random 90° rotation `p=0.3`;
- affine: shift до 8%, scale `0.8–1.2`, rotation ±15°, `p=0.5`;
- brightness/contrast `p=0.4`;
- hue/saturation/value `p=0.2`;
- JPEG q90–100 `p=0.25`;
- один из лёгких blur/noise/downscale `p=0.10`.

Frequency-аугментации намеренно мягкие: сильный blur или JPEG одновременно
регуляризует модель и уничтожает полезные forensic traces.

## 6. Архитектура модели

### 6.1. RGB encoder и decoder

- encoder: `tu-maxvit_tiny_tf_512.in1k`;
- рабочее разрешение: 576×576;
- инициализация scored run: relaxed warm-start из `tiom4eg-sota.pth`; отдельная
  загрузка ImageNet-весов отключена, поскольку encoder уже находится в checkpoint;
- decoder: UNet из `segmentation_models_pytorch`;
- decoder channels: `(128, 64, 32, 16, 8)`;
- SCSE attention выключен ради FLOPs;
- основной выход: один logit маски на пиксель.

Warm-start загружается в relaxed-режиме: совместимые по имени и форме тензоры
переносятся, а новые части объединённой архитектуры инициализируются заново.

### 6.2. Forensic stream

Параллельно RGB-энкодеру raw изображение проходит через:

- 9 фиксированных SRM high-pass filters;
- 3 обучаемых Bayar constrained filters.

Полученные 12 residual channels проходят через `abs` до downsampling. Это не
даёт положительным и отрицательным high-pass откликам взаимно погаситься при
average pooling. Далее выполняются pooling со stride 4 и projection в 16
каналов. После bilinear resize forensic-карта добавляется в последнюю decoder
feature map через zero-initialized `1×1` convolution.

Нулевая инициализация fusion сохраняет поведение pretrained RGB-модели в начале
обучения, после чего сеть постепенно подключает forensic evidence.

### 6.3. Image classifier и train-only heads

Classification head получает только последнюю feature map encoder и предсказывает
вероятность наличия манипуляции на всём кадре. В текущем режиме градиент от неё
не проходит через mask logits и не раздувает маленькие маски.

Во время обучения дополнительно используются:

- четыре auxiliary mask heads на промежуточных уровнях UNet decoder;
- edge head на финальной decoder feature map.

Эти головы улучшают supervision, но их outputs не используются на inference.

## 7. Loss, согласованный с AIC

Для positive-изображений основной mask loss:

```text
L_positive = 1.0 * BCE
           + 1.0 * SoftDice
           + 0.5 * LovaszHinge
```

Для negative основной BCE/Dice/Lovász не считается. Вместо требования нулевой
вероятности каждого пикселя используется area hinge:

```text
L_negative_area = 0.1 * relu(mean(sigmoid(mask_logits)) - 0.005)
```

Для всех изображений добавляется image-level classification BCE с весом `0.5`.

Deep supervision добавляет взвешенную сумму BCE + Dice с коэффициентом `0.25`.
Промежуточные уровни имеют относительные веса `0.15`, `0.35`, `0.55`, `1.0`.

Edge target строится как полоса вокруг бинарной GT-границы с radius 2. Edge loss
равен class-balanced BCE + Dice и входит в total loss с весом `0.2`.

Итогово:

```text
L = L_positive
  + L_negative_area
  + 0.5 * L_classification
  + 0.25 * L_auxiliary
  + 0.2 * L_edge
```

## 8. Оптимизация и стадии обучения

### Base

- 12 эпох;
- AdamW, weight decay `0.01`;
- decoder/head LR `2e-4`;
- encoder LR `4e-5` (`encoder_lr_scale=0.2`);
- warmup 5% шагов;
- cosine decay до 2% начального LR.

### Low-LR Lovász fine-tune

- инициализация из `base/best.pth`;
- 4 эпохи;
- основной LR `2e-5`;
- encoder LR `1e-5` (`encoder_lr_scale=0.5`);
- constant schedule без warmup.

На V100 используется FP16 autocast + GradScaler; на Ampere/Hopper код выбирает
BF16. Дополнительно включены channels-last, gradient clipping с нормой `1.0` и
EMA весов с decay `0.999`. Валидация и финальный inference по умолчанию используют
EMA state.

Каждая стадия сохраняет:

- `last.pth` после каждой эпохи — для точного resume вместе с optimizer,
  scheduler и scaler;
- `best.pth` — checkpoint с максимальным validation AIC;
- `history.json`, `best.json` и probability statistics лучшей эпохи.

`best.pth` хранит только одного победителя стадии: когда более поздняя эпоха
улучшает local AIC, предыдущий файл перезаписывается. Отдельные submitted
snapshots текущий pipeline автоматически не архивирует.

## 9. Validation и выбор порогов

Математика validation повторяет submission postprocessing:

1. один forward на изображении 576×576;
2. sigmoid маски;
3. bilinear resize probability map к размеру, который Dataset записал как
   `orig_h/orig_w`;
4. бинаризация в этом размере;
5. возможное обнуление по classification score или minimum area;
6. exact Dice/FPR/AIC.

За один проход модели собираются гистограммы, после чего перебираются:

- mask threshold от `0.05` до `0.95` с шагом `0.01`;
- classification threshold от `0.00` до `0.80` с шагом `0.01`;
- minimum area: `0`, `0.001`, `0.002`, `0.003`, `0.005`, `0.0075`, `0.01`.

Для обычных native-файлов это действительно исходные `H×W`. Для scored q98-run
Dataset видит уже подготовленное изображение 576×576, поэтому validation
остаётся на 576×576, тогда как test prediction возвращается в настоящее
исходное разрешение. Это оставшийся train/validation/test mismatch.

Параметры лучшей комбинации записываются внутрь checkpoint. Также логируются
Dice по диапазонам площади GT, median Dice и доля полных промахов.

## 10. Инференс и submission

`aic.predict` восстанавливает архитектуру из `checkpoint["args"]`, загружает EMA
веса и автоматически берёт validation thresholds из `checkpoint["best"]`.

Для каждого test-изображения:

1. RGB resize до 576×576;
2. один mixed-precision forward;
3. sigmoid и resize вероятностей в исходный размер;
4. pixel threshold;
5. если `P(manipulated) < cls_threshold` или площадь маски меньше `min_area`,
   маска полностью обнуляется;
6. результат сохраняется как одноканальный PNG со значениями `0/255`;
7. создаются `submission.csv` и `submission.zip`.

TTA, morphologic postprocessing и многомодельный ensemble в текущем лучшем
решении не используются.

## 11. FLOPs и latency

Текущая конфигурация MaxViT-T 576 с forensic stream и облегчённым decoder имеет
**98.929518144 strict GFLOPs** по
`torch.utils.flop_counter.FlopCounterMode`. Запас до лимита — только примерно
**1.0705 GFLOPs**.

Значение нельзя сравнивать напрямую с `thop`, `ptflops` или `fvcore`, которые
обычно считают MACs. Замер выполнен для eval-модели, поэтому train-only auxiliary
и edge heads в него не входят. Модель проходит лимит формально, но запас мал;
любая новая inference-голова требует повторного полного измерения. Финальный
end-to-end latency на H100 должен быть измерен отдельно: соблюдение FLOPs само
по себе не доказывает соблюдение 50 ms.

## 12. Автоматизация и каталоги

Основной online launcher читает `configs/train_best.yaml` и последовательно:

1. при отсутствии скачивает warm-start по URL из YAML;
2. параллельными HTTP Range-запросами с resume скачивает train и test;
3. параллельно распаковывает ZIP;
4. строит grouped индекс;
5. запускает обе стадии с автоматическим resume из `last.pth`;
6. создаёт submission из лучшего checkpoint последней стадии.

Последний пункт не означает global-best между стадиями: launcher всегда выбирает
`lovasz-finetune/best.pth`, даже если `base/best.pth` имеет более высокий AIC.
Перед финальной посылкой их необходимо сравнить вручную и запустить
`aic.predict` с выбранным checkpoint.

Структура артефактов:

```text
data/downloads/                  временные архивы и части загрузки
data/raw/                        распакованные данные
data/index/                      подготовленный индекс
checkpoints/<run>/<stage>/       best.pth, last.pth, JSON-метрики
logs/<run>/<stage>/              конфиг, split, train log, Comet state
submissions/<run>/               CSV и PNG-маски
submissions/<run>.zip            готовый архив
```

На compute nodes HSE используется `scripts/train_hse_offline.sbatch`: именно он
описывает scored q98 recipe. Скрипт не скачивает данные или веса, отключает
Comet и требует заранее существующие q98-изображения, нативные маски, индекс и
warm-start. Флаг `--mem` намеренно отсутствует из-за конфигурации SLURM кластера.

## 13. Логирование

При наличии `COMET_API_KEY` online launcher логирует в Comet:

- полную конфигурацию;
- train losses, LR и throughput;
- AIC, Dice, FPR и выбранные thresholds после каждой эпохи;
- area-slices и complete-miss rate;
- одни и те же positive/negative из train и размеченной validation на всех
  эпохах: input, GT, prediction, cls score и площадь маски;
- `best.json` и `history.json`.

Слово `test` в названиях фиксированных Comet-сэмплов означает validation split
из размеченного train. Настоящий конкурсный test во время обучения не читается.

## 14. Известные ограничения текущего решения

- Качество резко падает для GT меньше 3% площади кадра.
- Жёсткий classification gate уменьшает FPR, но удаляет часть настоящих малых
  positive-масок.
- `src_neg` численно доминируют среди negative train-сэмплов.
- Forensic stream подключён только к последней decoder feature map.
- Edge head получает сильный supervision, но отбрасывается на inference.
- Квадратный resize изменяет aspect ratio и ослабляет мелкие native traces.
- Threshold и checkpoint выбираются на одном validation split.
- Scored run валидируется на заранее подготовленных q98 576×576 изображениях,
  тогда как test prediction возвращается в нативный размер.
- Portable online launcher не создаёт q98-кэш и потому не воспроизводит scored
  data path буквально.
- `base/best.pth` эпохи 6 был перезаписан локально лучшей эпохой 7; точный
  submitted checkpoint нужно хранить отдельно.
- Автоматический launcher выбирает последнюю стадию, а не global-best стадию.
- Latency 50 ms необходимо подтвердить именно на H100.

Следующие эксперименты и их приоритеты описаны в
[`IMPROVEMENT_RECOMMENDATIONS.md`](IMPROVEMENT_RECOMMENDATIONS.md).
