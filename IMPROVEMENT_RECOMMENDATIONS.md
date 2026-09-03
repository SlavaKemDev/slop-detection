# Рекомендации по улучшению решения

Дата анализа: 2026-09-03.

Документ суммирует аудит текущего проекта, результатов двух решений, постановки
соревнования, презентации `Combined.pdf`, статьи
`Explaining AI-Image Detection: What the Heatmap Actually Shows` и актуальных
работ по локализации манипуляций изображений.

## 1. Краткий вывод

Текущий лучший локальный результат из `results/best.json`:

- AIC: **0.9344**;
- Dice positive: **0.8818**;
- FPR negative: **0.0063**;
- mask threshold: `0.74`;
- classification threshold: `0.0`.

При Dice `0.8818` даже полное устранение FPR подняло бы AIC лишь примерно до
`0.9372`. Чтобы получить AIC `0.96857` при текущем FPR, нужен Dice около
`0.9447`, то есть почти на 6.3 процентного пункта выше. Поэтому разрыв до
лидеров нельзя закрыть одной морфологией, дополнительными эпохами или более
точной настройкой классификационного порога.

Наиболее перспективные направления:

1. проверить повтор исходных сцен и масок между train и test;
2. проверить DINOv3 ViT-S/16 с LoRA и лёгким decoder вместо тяжёлого DPT;
3. привести training loss в соответствие с AIC, перестав требовать полностью
   пустую сегментацию на каждом negative;
4. исправить подавление сигнала в текущей SRM/Bayar-ветке;
5. ослабить аугментации, уничтожающие высокочастотный сигнал;
6. заменить запрещённый по FLOPs ансамбль на distillation, model soup или
   условный выбор одной модели.

## 2. Почему особенно важен аудит train-test overlap

В train обнаружены следующие зависимости:

- одна GT-маска переиспользуется до пяти раз;
- один исходник порождает несколько вариантов правки;
- варианты могут отличаться генератором, сохраняя сцену и область изменения;
- часть строк содержит исходное изображение `src`.

Текущий `aic/index.py` корректно объединяет такие примеры в группы при
train/validation split. Однако возможное пересечение этих групп с test пока не
проверено.

Разрыв между вторым и третьим местом лидерборда (`0.96638` против `0.94208`)
может указывать на dataset-specific сигнал. Это гипотеза, а не установленный
факт, но её нужно проверить до очередного большого architecture sweep.

### Что проверять

Построить поиск ближайших соседей test по трём уровням:

1. быстрый perceptual hash: pHash, dHash, PDQ;
2. глобальные embeddings: DINOv3, CLIP или текущий encoder;
3. локальная проверка кандидатов: keypoints, RANSAC, ECC/homography.

Искать совпадения test с:

- `train/src`;
- `train/img`;
- другими генерациями одной сцены;
- примерами с совпадающей или геометрически преобразованной GT-маской.

Если найден pristine-исходник test-изображения, можно локализовать правку через
выровненный image difference. Если найден другой отредактированный вариант той
же сцены и той же области, можно перенести train-маску после геометрического
выравнивания.

Такой алгоритм использует test только во время inference, но перенос масок через
обнаруженный overlap может трактоваться организаторами как эксплуатация утечки.
Перед использованием в финальном решении следует письменно уточнить его
допустимость.

## 3. Что полезно из материалов друзей

### 3.1. Симметричный контроль истории кодирования

Главный практический результат статьи: почти идеальный PR-AUC `0.9999` упал до
`0.7254`, когда synthetic-сторона теста была перекодирована в формат real.
Односторонняя «починка» также не решила проблему: модель научилась различать
собственный re-encoder и остальные изображения. Основной измеренный выигрыш дал
одинаковый финальный encode обеих сторон.

Для нашего проекта из этого следуют два правила:

- codec history необходимо измерять отдельно от семантики;
- преобразование только `src_neg` недостаточно считать доказательством полного
  устранения shortcut.

Нужно провести факторный эксперимент:

| Train positives | Stage1 negatives | `src` negatives | Назначение |
|---|---|---|---|
| native | native | q100 | текущий вариант |
| одинаковый финальный q100 | одинаковый q100 | одинаковый q100 | симметричный encode |
| native | native | исключены | контроль влияния `src` |
| native + mild JPEG aug | native + mild JPEG aug | q100 + mild JPEG aug | мягкая устойчивость |

Важно проверять модель и на native validation, и на нескольких контролируемых
re-encode версиях. Победителя для соревнования выбирать по native AIC, а
re-encode использовать как диагностику зависимости от shortcut.

### 3.2. Разделение visual и forensic каналов

В статье visual embedding и дешёвые FFT/SRM statistics рассматриваются отдельно.
Это полезнее, чем смешивать residuals с RGB до pretrained encoder. Текущий проект
уже следует этой идее, но реализация forensic-ветки требует исправления,
описанного ниже.

### 3.3. Frozen backbone и ограниченная адаптация

Авторы замораживают большой visual encoder, потому что 13 тысяч synthetic
примеров недостаточно, чтобы безопасно полностью дообучать большой ViT. В нашей
задаче данных больше, но наблюдаемое переобучение и слабый результат полностью
дообученного DINOv3 показывают, что стоит проверить:

- frozen backbone + decoder;
- LoRA на attention QKV;
- layer-wise learning-rate decay;
- замороженные ранние стадии и обучаемые последние стадии.

### 3.4. Holdout целых семейств генераторов

Случайный grouped split не показывает, насколько решение переносится на
незнакомый generator family. Нужен диагностический leave-one-family-out или хотя
бы отчёт метрик по источникам и методам генерации. Это не обязательно должно
стать главным checkpoint-selection split для лидерборда, но покажет, какие
источники формируют ошибки.

### 3.5. Аудит GT против реально изменённых пикселей

В статье requested intervention mask заметно отличается от фактической области
pixel changes, причём величина leakage зависит от генератора. Для stage1 нужно
повторить аудит на строках с `src`:

- построить robust difference `src` против `img` после alignment;
- измерить долю изменения в core, boundary ring и за пределами GT;
- разбить статистику по generator, inpainting method и размеру маски;
- проверить, не учится ли модель предсказывать фактический diff вместо
  конкурсной GT-маски.

### 3.6. Что из материалов не подходит

Их `object_region` и `region_ensemble` — методы объяснения image classifier, а
не обученные сегментаторы. Детектор срабатывает только на 142 из 368 локальных
правок, а построение heatmap занимает секунды на изображение. Это несовместимо с
лимитом 50 ms и не должно заменять основной segmentation pipeline.

Кроме того, их собственный датасет нельзя добавлять в обучение: условие
разрешает только данные соревнования.

## 4. Проблемы текущей модели и loss

### 4.1. Сегментационный loss слишком строго штрафует negative

Сейчас Focal/BCE и Dice считаются на всех изображениях, включая negative, а
balanced sampler поднимает долю negative до 30%. Модель учится занулять каждый
negative-пиксель, хотя AIC штрафует кадр только при площади предсказания не
меньше 1%.

Это расходует ёмкость модели на уже почти решённую часть метрики и может
вынуждать использовать высокий mask threshold, ухудшая границы positive-масок.

Рекомендуемый вариант:

```text
positive:
    focal/bce + dice/tversky + boundary

negative:
    image classification loss
    + differentiable area hinge:
      relu(mean(sigmoid(mask_logits)) - target_area)
```

Проверить `target_area` в диапазоне `0.003–0.008` и `neg_fraction`:

- `0.05`;
- `0.10`;
- `0.15`;
- текущий `0.30` как контроль.

### 4.2. Classification loss может раздувать маленькие маски

В `aic/model.py` классификатор получает средний top-1% mask-logit. Этот признак
не отсоединён от вычислительного графа, поэтому image-level BCE распространяет
градиент обратно в segmentation mask.

В train есть 3024 positive-маски площадью менее 1%. Для них такая связь может
поощрять модель поднимать отклик примерно на 1% изображения, то есть
переоценивать истинную область.

Абляции:

1. `mask_evidence.detach()`;
2. classification head только от encoder features;
3. top-k `0.1%`, `0.25%`, `0.5%`, `1%`;
4. ConvGeM или log-sum-exp pooling маски вместо жёсткого top-k;
5. полностью отключённый classification loss.

Текущий лучший checkpoint сам выбрал `cls_threshold=0.0`, поэтому полезность
головы уже выглядит сомнительно и должна быть подтверждена отдельной абляцией.

### 4.3. Edge supervision почти не влияет

В `results/history.json` edge loss находится около `0.003`. При весе `0.2` его
вклад в total loss составляет около `0.0006`, то есть значительно меньше одного
процента. Кроме того, edge head используется только при обучении и не участвует
в итоговой маске.

Рекомендуется:

- balanced boundary BCE или boundary Dice;
- boundary band шириной 2–4 пикселя вместо однопиксельного контура;
- подобрать вес по реальному градиентному вкладу, а не по исходному масштабу;
- добавить edge-logit как вход refinement head основной маски;
- сравнить с distance-transform supervision.

### 4.4. Удаляется информация мягких GT-границ

Около половины GT-масок содержат больше двух значений, но loader сразу переводит
их в `(mask > 128)`. Для evaluation нужна бинарная маска, однако при обучении
полезно сохранить антиалиасную границу как soft target.

Проверить:

- `mask_float = mask / 255` с bilinear resize при обучении;
- бинарную маску только для Dice-части;
- soft target для BCE/Focal и boundary supervision;
- core/ring/outside targets через erosion/dilation.

## 5. Исправление forensic-ветки

Текущий путь:

```text
RGB -> SRM/Bayar signed residuals -> avg_pool2d -> Conv -> BN -> SiLU
```

Проблема: average pooling выполняется над знаковыми high-pass residuals до
нелинейности. Положительные и отрицательные отклики взаимно гасятся, поэтому
ветка может передавать существенно меньше forensic-информации, чем ожидается.

Проверить следующие варианты, начиная с самого дешёвого:

1. `abs(residuals) -> avg_pool2d`;
2. TLU/clamp, как в steganalysis residual networks;
3. square или `log1p(abs(residuals))`;
4. `Conv/BN/SiLU -> stride-4 Conv` вместо average pooling;
5. отдельные statistics: mean absolute response, variance, kurtosis;
6. fusion forensic features на `/4` и `/8`, а не только в последнюю decoder map;
7. небольшой DCT/JPEG-grid stream.

Каждую сборку нужно проверить с `torch.utils.flop_counter.FlopCounterMode`.
У MaxViT остаётся около 8.6 strict GFLOPs запаса, поэтому ветка должна оставаться
маленькой.

## 6. Архитектуры, которые стоит проверить

### 6.1. DINOv3 ViT-S/16 + LoRA + tiny decoder

Это главный новый архитектурный кандидат. Работа 2026 года показывает, что для
image forensics LoRA на frozen DINOv3 стабильно сильнее полного fine-tuning, а
ViT-S уже превосходит ряд специализированных моделей.

Предлагаемая конфигурация:

```text
DINOv3 ViT-S/16
LoRA QKV rank 32 или 64
features из нескольких transformer blocks
1x1 projection + маленький FPN/MLP decoder
лёгкий /4 RGB или forensic edge refinement
выход 1xHxW
```

Размеры для проверки: сначала 512, затем 576. Предыдущий результат DINOv3+DPT
на 284.5 GFLOPs не опровергает этот вариант: основную стоимость там создавал
тяжёлый decoder. Новый вариант должен измеряться отдельно.

### 6.2. DiffusionPrint-подобный patch encoder на разрешённых данных

DiffusionPrint обучает patch-level forensic representation контрастивно и
использует dense feature map как вторую модальность сегментатора. Наш stage1
подходит для аналогичного pretraining:

- real patch из `src`;
- generated patch внутри GT;
- hard negatives с совпадающим содержанием;
- повтор одной сцены у разных генераторов;
- generator-aware auxiliary classification.

Можно обучить маленький CNN на native patches 64–128 px, затем заморозить его и
подмешать features в основной decoder. Это использует только разрешённые данные
и сохраняет single-pass inference.

### 6.3. Идеи MVSS-Net, CAT-Net и TruFor

Полностью переносить эти модели не обязательно. Полезные компоненты:

- MVSS-Net: отдельная noise branch, edge supervision и image/pixel multi-scale
  supervision;
- CAT-Net: DCT/compression stream;
- TruFor: RGB + learned noise fingerprint и reliability map;
- APSC-Net: adaptive multi-scale fusion и classification-aware threshold.

Для нашей задачи разумнее реализовывать отдельные дешёвые компоненты поверх уже
сильного encoder, чем сразу переносить тяжёлую полную архитектуру.

### 6.4. Итеративный refinement

RITA показывает пользу последовательного уточнения маски. Полный
autoregressive pipeline может оказаться слишком дорогим, но можно проверить
двухшаговый decoder с общим backbone:

```text
coarse mask -> cheap refinement head(image features, coarse mask) -> final mask
```

Если повторно используется только decoder, а не backbone, дополнительная
стоимость может остаться небольшой.

## 7. Аугментации и разрешение

### 7.1. Frequency-аугментации могут уничтожать полезный сигнал

Текущий `base` preset:

- JPEG `q55–100` с вероятностью 0.5;
- blur/noise/downscale с общей вероятностью 0.3;
- всё это применяется после квадратного resize.

Это полезно для общей robustness, но train `img` и test проходят один и тот же
официальный q100 pipeline. Для leaderboard модель, возможно, должна использовать
этот сигнал, а не становиться полностью к нему инвариантной.

Минимальный sweep:

| Preset | JPEG | Blur/noise/downscale |
|---|---:|---:|
| `no_freq` | нет | нет |
| `mild_freq` | q90–100, p=0.25 | p=0.10 |
| `base` | q55–100, p=0.50 | p=0.30 |
| `strong_freq` | текущий усиленный вариант | текущий усиленный вариант |

Сравнивать нужно не только общий AIC, но и Dice по generator/source и
устойчивость под контролируемым re-encode.

### 7.2. 576 имеет смысл, но не решает весь разрыв

Высокочастотный forensic-сигнал заметно ослабевает после resize. Поэтому 576
остаётся полезным направлением, особенно для ViT-S с лёгкой головой. Однако два
решения около 0.93 показывают, что само разрешение не даёт нужного скачка до
0.968.

### 7.3. Native patch supervision

Для forensic encoder можно обучаться на native patches до глобального resize.
Это сохраняет JPEG/DCT/noise traces. На inference нужно либо вычислять такой
stream дешёво на 576, либо включить его в модель так, чтобы preprocessing и его
время входили в проверяемый pipeline.

## 8. Thresholding и постпроцессинг

### 8.1. Classification-aware dynamic threshold

Вместо жёсткого обнуления маски по classification score проверить порог вида:

```text
mask_threshold = clip(a - b * P(manipulated), low, high)
```

Для уверенного positive порог уменьшается, восстанавливая границы и слабые
пиксели; для вероятного negative увеличивается. Параметры подбирать только на
validation/OOF. Такой подход используется в APSC-Net.

### 8.2. Стабильность выбора порога

В текущей истории mask threshold скачет примерно от `0.53` до `0.76`, а лучший
checkpoint резко выбирает `0.74` и `cls_threshold=0`. Это признак дисперсии
checkpoint/threshold selection. На validation около 795 настоящих negative, и
одна ошибка изменяет FPR примерно на `0.00126`.

Рекомендуется:

- bootstrap доверительный интервал AIC;
- выбирать пороги по среднему нескольких folds/seeds;
- сохранять validation probability maps;
- разделить checkpoint selection и окончательную настройку порогов;
- предпочитать широкое стабильное плато узкому максимуму.

### 8.3. Морфология — низший приоритет

Анализ текущего `results/final.zip`:

- 2160 масок;
- 211 полностью пустых, то есть 9.77%;
- у непустых масок медиана числа connected components равна 1;
- медианная доля крупнейшей компоненты равна 100%;
- только 48 непустых предсказаний имеют площадь менее 1%.

Следовательно, largest-component filtering и hole filling могут дать небольшой
прирост, но не объясняют разрыв до топ-1. Их нужно подбирать на validation и не
удалять автоматически небольшие secondary regions.

## 9. Как использовать две текущие модели при лимите FLOPs

Прямой ансамбль двух моделей стоит примерно `91.4 + 98 = 189.4` strict GFLOPs
на изображение и нарушает лимит 100 GFLOPs. Готовый blend PNG-масок также не
будет воспроизводим допустимым inference pipeline.

### Допустимые альтернативы

#### Distillation

Использовать обе модели как teachers только на train/OOF и обучить один student:

- основной supervision — GT;
- soft mask/logit consensus teachers — дополнительный loss;
- disagreement map — повышенный вес трудных областей;
- никаких test pseudo-labels.

#### Model soup

Обучить несколько запусков одной архитектуры из общей pretrained
инициализации, затем усреднить веса. Inference остаётся одним forward.

Текущий `aic/soup.py` следует проверить и дополнить:

- пересчётом BatchNorm statistics после averaging;
- оценкой soup на отдельной calibration split;
- вариантами seed, augmentation и loss weights;
- сравнением uniform, greedy и линейной интерполяции лучших пар.

#### Conditional routing

Сначала измерить per-image oracle: сколько даёт выбор лучшей из двух моделей для
каждого validation-примера. Если выигрыш велик и выбор предсказуем по дешёвым
признакам, использовать router, запускающий только одну модель.

Возможные признаки:

- исходный размер и aspect ratio;
- дешёвые FFT/SRM statistics;
- confidence/entropy предварительной лёгкой головы;
- источник, предсказанный маленьким классификатором.

Router плюс выбранная модель должны укладываться в 100 GFLOPs в худшем случае,
а не только в среднем.

## 10. Необходимая диагностика

До следующего большого обучения нужно сохранить нативные probability maps на
validation для обеих моделей и построить:

1. Dice по generator/source;
2. Dice по площади GT: `<1%`, `1–5%`, `5–20%`, `20–50%`, `>50%`;
3. Dice по типу правки: insert/remove/replace/inpaint;
4. Dice core, boundary ring и outside;
5. FPR отдельно на stage1 negative и `src` negative;
6. calibration classification score;
7. корреляцию ошибок двух моделей;
8. probability-blend oracle;
9. per-image model-selection oracle;
10. влияние threshold, dilation/erosion и component filtering.

Probability blending нужно исследовать до бинаризации. OR/AND уже бинарных
масок скрывает информацию и обычно даёт худший потолок.

## 11. Приоритетный план экспериментов

### Этап 0. Без полного обучения

1. Train-test near-duplicate/retrieval audit.
2. Сохранение и анализ validation probabilities двух моделей.
3. Oracle blend и oracle router.
4. Error slices по generator, area и boundary.
5. Bootstrap стабильности thresholds.

### Этап 1. Четыре параллельные короткие абляции

| Эксперимент | Изменение | Главный вопрос |
|---|---|---|
| E1 | positive-only mask loss + negative area hinge + `neg_fraction=0.1` | мешает ли избыточное подавление negative Dice на positive? |
| E2 | `detach(mask_evidence)` и независимый cls head | раздувает ли classification loss маленькие маски? |
| E3 | `abs/TLU` перед forensic downsample + нормальный boundary loss | работает ли forensic/edge supervision фактически? |
| E4 | `no_freq` или `mild_freq` augmentation | уничтожает ли текущая augmentation полезные traces? |

Для раннего сравнения использовать одинаковый split, seed, число sampled images
и короткое расписание. Победителей затем обучать полноценно.

### Этап 2. Новый архитектурный кандидат

1. Локальный smoke DINOv3 ViT-S LoRA + tiny decoder.
2. Строгий FLOP count на 512 и 576.
3. Короткое обучение на одном split.
4. Только после положительного сигнала — полный прогон.

### Этап 3. Single-model ensemble effect

1. 3–4 запуска лучшего рецепта с разными seed/augmentation.
2. Soup с BatchNorm recalibration.
3. Если soup недостаточен — distillation двух архитектур.
4. Router проверять только при высоком per-image oracle и дешёвом предсказуемом
   правиле выбора.

## 12. Критерии принятия изменений

Не следует принимать эксперимент только по одному максимальному AIC. Для
каждого кандидата сохранять:

- AIC и bootstrap interval;
- Dice positive;
- FPR на настоящих stage1 negatives;
- Dice по размерам маски и генераторам;
- стабильность порога;
- strict GFLOPs через `FlopCounterMode`;
- batch-1 latency на H100 или максимально близком доступном GPU;
- все preprocessing operations, входящие в inference.

Минимальный кандидат на полный прогон должен улучшать Dice без заметного роста
FPR и показывать прирост не в одной случайной подгруппе.

## 13. Что не стоит делать

- Не запускать две модели на каждом изображении: это превышает FLOPs.
- Не использовать TTA из нескольких forward passes без отдельного расчёта общей
  стоимости.
- Не обучаться на test или его pseudo-labels.
- Не добавлять внешние forensic datasets, включая датасет друзей.
- Не выбирать threshold по leaderboard.
- Не считать увеличение разрешения достаточным объяснением всего разрыва.
- Не продолжать текущий рецепт ещё десятки эпох без изменения регуляризации:
  train loss уже падает при почти остановившемся validation Dice.
- Не использовать агрессивный cutout с неизменённой GT-маской: он создаёт
  заведомо неверные pixel labels в закрытой области.

## 14. Источники

Локальные материалы:

- `/Users/chertan/Downloads/Combined.pdf`;
- `/Users/chertan/Downloads/2607.29581v1.pdf`;
- `/Users/chertan/Downloads/arXiv-2607.29581v1/main.tex`.

Внешние первичные источники:

- [DINOv3 Beats Specialized Detectors: A Simple Foundation Model Baseline for Image Forensics](https://arxiv.org/abs/2604.16083)
- [официальная реализация DINOv3-IML](https://github.com/Irennnne/DINOv3-IML)
- [Towards Modern Image Manipulation Localization: A Large-Scale Dataset and Novel Methods](https://openaccess.thecvf.com/content/CVPR2024/papers/Qu_Towards_Modern_Image_Manipulation_Localization_A_Large-Scale_Dataset_and_Novel_CVPR_2024_paper.pdf)
- [MVSS-Net: Image Manipulation Detection by Multi-View Multi-Scale Supervision](https://openaccess.thecvf.com/content/ICCV2021/papers/Chen_Image_Manipulation_Detection_by_Multi-View_Multi-Scale_Supervision_ICCV_2021_paper.pdf)
- [CAT-Net: Compression Artifact Tracing Network](https://openaccess.thecvf.com/content/WACV2021/html/Kwon_CAT-Net_Compression_Artifact_Tracing_Network_for_Detection_and_Localization_of_WACV_2021_paper.html)
- [TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and Localization](https://openaccess.thecvf.com/content/CVPR2023/html/Guillaro_TruFor_Leveraging_All-Round_Clues_for_Trustworthy_Image_Forgery_Detection_and_CVPR_2023_paper.html)
- [DiffusionPrint: Learning Generative Fingerprints for Diffusion-Based Inpainting Localization](https://openaccess.thecvf.com/content/CVPR2026W/AIMS/html/Giakoumoglou_DiffusionPrint_Learning_Generative_Fingerprints_for_Diffusion-Based_Inpainting_Localization_CVPRW_2026_paper.html)
- [Revisiting Image Manipulation Localization under Realistic Manipulation Scenarios](https://openaccess.thecvf.com/content/CVPR2026F/html/Zhu_Revisiting_Image_Manipulation_Localization_under_Realistic_Manipulation_Scenarios_CVPRF_2026_paper.html)
- [Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time](https://proceedings.mlr.press/v162/wortsman22a.html)

## 15. Вычислительные ограничения

Никакие большие вычисления и скачивания в рамках этого анализа не запускались.
Перед полным overlap-аудитом, скачиванием новых pretrained weights или запуском
серии экспериментов нужно отдельно выбрать площадку: локальный smoke,
SLURM-кластер или Kaggle.
