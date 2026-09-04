# Рекомендации по дальнейшему улучшению

Дата актуализации: 2026-09-04.

Этот документ содержит только ещё не реализованные или не проверенные
экспериментально направления. Описание уже работающего решения вынесено в
[`SOLUTION.md`](SOLUTION.md).

## 1. Текущая точка отсчёта

Лучший подтверждённый результат на hidden test — **0.9412230411210415** у
checkpoint эпохи 6 base-стадии. Его локальная метрика равна **0.9437613**.
Лучший локальный checkpoint на момент аудита получен на эпохе 7:

| Метрика | Значение |
|---|---:|
| AIC | 0.9446515 |
| Dice positive | 0.9012433 |
| FPR на official `stage1_neg` | 0.0075472 |
| mask threshold | 0.50 |
| classification threshold | 0.80 |
| minimum predicted area | 0.0 |

Это важное изменение относительно предыдущего аудита: FPR уже не является
главным ограничением. Даже при нулевом FPR текущий Dice дал бы AIC около
`0.9481`. Для AIC `0.96857` при текущем FPR нужен Dice примерно `0.9458`, то
есть основной разрыв теперь находится в локализации positive-примеров.

### Где именно теряется Dice

| Площадь GT | Dice | Число примеров |
|---|---:|---:|
| `<1%` | 0.5334 | 161 |
| `1–3%` | 0.6655 | 503 |
| `3–8%` | 0.8730 | 1155 |
| `8–16%` | 0.9155 | 1349 |
| `16–30%` | 0.9570 | 1374 |
| `≥30%` | 0.9721 | 1616 |

Медианный Dice равен `0.9708`, но `2.97%` positive-кадров имеют Dice ниже
`0.1`. Следовательно, проблема — не типичная маска, а длинный хвост сложных и
маленьких правок.

### Как читать рекомендации с учётом FLOPs

Текущая модель занимает **98.9295 из 100 strict GFLOPs**. Перечисленные ниже
идеи — очередь независимых экспериментов, а не набор модулей, которые нужно
одновременно добавить в финальную модель. Оценки ожидаемого прироста также не
складываются.

| Группа | Пункты | Можно объединять? | Итоговая стоимость |
|---|---|---|---:|
| FLOPs-безопасный стек | sampling, gate calibration, negative balance, model soup, pseudo-label training, distillation | да | около 98.93 GFLOPs |
| Перераспределение архитектуры | edge refinement, multi-scale forensic, DCT/reliability | только один победивший вариант и только с компенсирующим упрощением других блоков | строго <100 GFLOPs |
| Альтернативная модель | DINOv3 ViT-S/16 + tiny decoder | нет, она заменяет MaxViT | сначала измерить, затем обучать |

При текущем запасе `1.0705` GFLOPs безопаснее сначала исчерпать улучшения,
которые меняют только обучение, веса или постобработку. Любое изменение графа
инференса принимается только после повторного замера всей модели, а не стоимости
добавленного блока отдельно.

## 2. Приоритет 0: выбрать и воспроизвести правильный image preprocessing

Подтверждённый hidden score получен на HSE-кэше `data_q98`, а не на data path
переносимого YAML-launcher. В кэше и `img`, и `src` заранее приведены PIL
Bicubic к 576×576 и сохранены как JPEG q98 4:4:4. Локальная validation этого
запуска также читает q98 576×576, тогда как test inference читает нативные
изображения, ресайзит их в модели и возвращает prediction в исходный размер.

До новых архитектурных запусков необходимо провести контролируемый A/B на одном
grouped split и одной общей validation:

1. train на q98-кэше;
2. train на оригинальных байтах;
3. обе модели валидировать на одной и той же native validation;
4. отдельно проверить symmetric q98 validation только как domain diagnostic;
5. победивший preprocessing перенести в репозиторий и notebook, чтобы чистый
   запуск воспроизводил scored recipe, а не только архитектуру.

Этот пункт не меняет inference FLOPs, но блокирует корректную интерпретацию всех
следующих экспериментов. Пока A/B не завершён, нельзя приписывать разницу модели,
если одновременно менялся q98/native data path.

## 3. Приоритет 1: hard-example и area-balanced sampling

В коде уже есть параметр `small_boost`, но в лучшем рецепте он равен `0.0`.
Это первое изменение, которое стоит проверить: оно не добавляет ни одного FLOP
на инференсе и напрямую бьёт в самый слабый срез.

Рекомендуемый sweep:

| Запуск | `small_boost` | Остальные параметры |
|---|---:|---|
| контроль | 0.0 | текущий рецепт |
| S1 | 0.25 | без изменений |
| S2 | 0.50 | без изменений |
| S3 | 0.75 | без изменений |

Одновременно нужно логировать не только общий Dice, но и шесть существующих
area-buckets. Победитель должен улучшать `<1%` и `1–3%`, не снижая заметно
`≥8%`.

Следующий шаг после sampler — маска-ориентированное масштабирование. Для части
positive-примеров следует делать crop вокруг GT с переменным контекстом и затем
resize до 576. Нельзя всегда центрировать правку: иначе положение объекта станет
shortcut. Разумная смесь — примерно 25–40% mask-aware crops и остальные кадры
целиком.

Ожидаемый эффект: **+0.003–0.008 AIC**, без дополнительных inference FLOPs.
Оценка ориентировочная и не складывается с эффектами остальных пунктов.

## 4. Приоритет 2: заменить жёсткий classifier gate калиброванным решением

Текущий лучший checkpoint использует `cls_threshold=0.8`. На validation это
снижает FPR с примерно `0.0277` до `0.00755`, но одновременно уменьшает
positive Dice с `0.90544` до `0.90124` и полностью подавляет 92 positive-маски.
Особенно сильно страдают маленькие области: подавлено 25 из 161 масок `<1%` и
23 из 503 масок `1–3%`.

Необходимо сохранить OOF probability maps и сравнить три дешёвых варианта:

1. динамический pixel threshold:

   ```text
   threshold = clip(a - b * P(manipulated), low, high)
   ```

2. обнуление только при одновременном выполнении нескольких условий: низкий
   `P(manipulated)`, низкий top-k mask confidence и малая предсказанная площадь;
3. маленький калибратор над `cls_probability`, площадью, top-k confidence и
   entropy маски. Он обучается только на OOF/validation-признаках, без test.

Параметры нельзя подбирать на том же наборе, по которому выбирается checkpoint.
Нужны отдельная calibration-часть либо out-of-fold predictions. При текущих 795
official negative одна ложная тревога меняет FPR примерно на `0.00126`, поэтому
также нужен bootstrap interval и выбор широкого устойчивого плато порогов.

Теоретический потолок идеального восстановления полезных масок, отброшенных
текущим gate, при сохранении текущего FPR — около **+0.0023 AIC**. Реалистичный
ожидаемый эффект: **+0.001–0.003 AIC**, FLOPs пренебрежимо малы.

## 5. Приоритет 3: несколько seed и model soup

Инфраструктура `aic/soup.py` уже реализована, включая пересчёт BatchNorm
statistics, но несколько полноценных seed-run ещё не обучены и soup не
проверен. Это способ получить часть эффекта ансамбля при одном forward.

План:

1. обучить лучший рецепт с seed `42`, `43`, `44` и, если позволяет бюджет, `45`;
2. не менять одновременно архитектуру, split и расписание — веса должны лежать
   в одной basin и быть совместимы для averaging;
3. сравнить лучший одиночный checkpoint, uniform soup и greedy soup;
4. пересчитать BatchNorm statistics на train после каждого усреднения;
5. подбирать состав soup на calibration split, а финальные пороги — по OOF.

Ожидаемый эффект: **+0.001–0.004 AIC**, без роста inference FLOPs или latency.
Прямой ансамбль logits запрещён практическим бюджетом: два MaxViT-forward дают
примерно 197.9 strict GFLOPs.

## 6. Приоритет 4: исправить состав negative-сэмплов и проверить codec shortcut

В индексе примерно 42.5 тысячи `src_neg` и 3.2 тысячи official `stage1_neg`.
Balanced sampler задаёт общую долю negative `0.10`, но внутри negative выбирает
примеры пропорционально их количеству. Поэтому подавляющее большинство
negative-batch составляют искусственно добавленные `src`, тогда как FPR
валидации считается по official negative.

Нужен трёхклассовый sampler с отдельными квотами. Начальный sweep:

| Positive | Official negative | `src` negative |
|---:|---:|---:|
| 90% | 5% | 5% |
| 90% | 7.5% | 2.5% |
| 85% | 7.5% | 7.5% |

В portable pipeline `src` читается из исходного JPEG и перекодируется в q100.
В scored pipeline `src` сначала был сохранён в q98-кэш, а loader затем повторно
перекодирует его в q100; positive и official negative остаются q98. Ни одна
цепочка не гарантирует полного устранения codec shortcut. Поэтому необходим
факторный контроль:

- текущие q98 positive/official negative + q98->q100 `src`;
- native positive/official negative + native->q100 `src`;
- без `src_neg`;
- с ограничением числа `src_neg` до числа official negative;
- одинаковый финальный encode всех трёх групп;
- symmetric mild JPEG augmentation всех групп.

Главный критерий — общая native validation AIC; q98/re-encode validation
используется только как диагностика shortcut. Ожидаемый эффект: **0–+0.003
AIC**. Возможен и отрицательный результат, если codec history совпадает с
полезным test-сигналом.

## 7. Условный эксперимент: использовать edge prediction в итоговой маске

Edge head сейчас обучается, но его logits отбрасываются на inference. В поздних
эпохах взвешенный edge-loss составляет около 30% total loss, то есть заметная
часть градиента оптимизирует только общие decoder features.

Стоит добавить один дешёвый residual refinement:

```text
decoded features + coarse mask logits + edge logits
    -> 2–3 depthwise/separable conv
    -> residual correction
    -> final mask logits
```

Edge head должен участвовать в единственном forward, а не запускать повторный
backbone. Полезно сравнить boundary band, distance-transform target и
edge-guided correction отдельно.

Текущая модель уже занимает `98.9295` из 100 strict GFLOPs, поэтому refinement
должен стоить не более примерно **1.0 GFLOP**, либо сначала нужно освободить
бюджет уменьшением decoder. Практические варианты — `1x1` correction или одна
depthwise-separable свёртка на низком разрешении. Более тяжёлую голову нельзя
добавлять поверх текущей модели. Ожидаемый эффект: **+0.001–0.004 AIC**,
прежде всего на границах средних и маленьких масок.

## 8. Альтернативное перераспределение FLOPs: усилить forensic stream

Текущая ветка извлекает 12 SRM/Bayar residual channels, переводит их в 16
каналов на `/4` и добавляет только в последнюю карту decoder. Это дешёво, но
слишком неглубоко: decoder не видит forensic evidence на нескольких масштабах.

Следующие варианты проверяются по одному:

1. fusion forensic features в decoder уровнях `/8` и `/4`;
2. отдельные `mean(abs)`, variance и `log1p(abs)` statistics;
3. компактный JPEG/DCT-grid stream;
4. spatial reliability/confidence map, модулирующая RGB-features;
5. небольшой native-patch encoder, обученный контрастивно и затем замороженный.

Текущая модель занимает **98.9295 strict GFLOPs** при 576×576, поэтому её
фактический запас — только **1.0705 GFLOPs**. Multi-scale fusion или DCT stream
стоимостью 2–8 GFLOPs поверх неё не помещаются. Сначала необходимо освободить
бюджет одним из способов:

- ещё уменьшить decoder channels;
- упростить последний decoder block;
- выполнять новый stream на `/8` или `/16` и использовать только дешёвую
  channel modulation;
- перейти на encoder с меньшей базовой стоимостью.

Каждую комбинацию нужно целиком измерять через
`torch.utils.flop_counter.FlopCounterMode`, а финальный latency — batch 1 на
H100. Без предварительного удешевления допустимо добавить не более примерно
1.0 GFLOP, причём лучше оставить запас на непосчитанные операции.

Ожидаемый эффект после перераспределения, а не увеличения FLOPs-бюджета:
**+0.002–0.007 AIC**.

## 9. Разрешённое использование `nanobanana`

`nanobanana` — предоставленный организаторами набор пар `src/img` без GT, поэтому
его можно использовать для pretraining или pseudo-labeling. Конкурсный test для
этого использовать категорически нельзя.

Безопасный план pseudo-labeling:

1. на размеченных stage1-парах с `src` построить robust difference после
   alignment и измерить его Dice с GT;
2. обучить teacher на stage1 и получить soft masks для `nanobanana/img`;
3. объединить teacher confidence с aligned `abs(src-img)`, отбрасывая
   неуверенные и плохо выровненные пары;
4. сначала обучать student с малым весом pseudo-loss, затем дообучить только на
   настоящем stage1 GT;
5. не переносить в pseudo-mask все изменившиеся пиксели автоматически: реальный
   image difference может быть шире конкурсной семантической маски.

Менее рискованный вариант — contrastive patch pretraining без жёстких
pseudo-masks: positive/generated patches брать из уверенных областей `img`, а
content-matched real patches — из соответствующего `src`. Это близко к идее
[DiffusionPrint](https://arxiv.org/abs/2604.12443).

Чтобы не увеличить FLOPs, pseudo-labeling должен дообучать ту же MaxViT-модель,
а contrastive pretraining — инициализировать уже существующий forensic stream
или использоваться через distillation. Добавлять отдельный patch encoder поверх
текущей модели нельзя без компенсирующего удешевления.

Ожидаемый эффект: **+0.003–0.010 AIC**, но дисперсия высокая из-за возможного
шума pseudo-labels. При описанной схеме стоимость инференса не меняется.

## 10. Альтернативная архитектура: DINOv3 ViT-S/16 + LoRA

Это кандидат с наибольшим потенциальным выигрышем, но и с максимальным риском.
[DINOv3-IML](https://arxiv.org/abs/2604.16083) показывает, что frozen DINOv3 с
LoRA на QKV может превосходить full fine-tuning в data-scarce image forensics.
Предыдущий тяжёлый DINOv3+DPT результат к этому варианту не относится: DPT был
главным источником лишних FLOPs.

Минимальная конфигурация для проверки:

```text
DINOv3 ViT-S/16
LoRA QKV rank 32 или 64
features нескольких transformer blocks
1x1 projections + tiny FPN/Conv3 decoder
лёгкий /4 edge/forensic refinement
```

Порядок эксперимента:

1. посчитать strict FLOPs на 512 до скачивания/полного обучения;
2. проверить короткий запуск на том же split и тех же area-slices;
3. только при положительном сигнале считать 576;
4. сравнить LoRA, frozen backbone и layer-wise LR decay;
5. не переходить на ViT-B/L без доказанного соблюдения 100 GFLOPs и 50 ms.

Ожидаемый эффект: **+0.005–0.020 AIC либо регрессия**. Это отдельная замена
MaxViT, а не дополнительная ветка поверх него.

## 11. Distillation специализированных teachers

Если DINOv3-IML или multi-spectral модель улучшит validation, но не уложится в
ограничения, её следует использовать только как teacher на train/OOF:

- настоящий GT остаётся главным supervision;
- soft teacher mask получает малый дополнительный вес;
- disagreement teacher/GT увеличивает sampling трудных областей;
- student остаётся единственной MaxViT-моделью на inference;
- test pseudo-labels не создаются.

В качестве архитектурных источников полезны multi-scale/multi-spectral идеи
[M2SFormer](https://arxiv.org/abs/2506.20922), параллельная micro/macro обработка
[Mesorch](https://ojs.aaai.org/index.php/AAAI/article/view/33198) и
classification-aware multi-scale fusion из
[MIML/APSC-Net](https://openaccess.thecvf.com/content/CVPR2024/papers/Qu_Towards_Modern_Image_Manipulation_Localization_A_Large-Scale_Dataset_and_Novel_CVPR_2024_paper.pdf).

Ожидаемый эффект distillation: **+0.002–0.008 AIC**, без роста inference FLOPs.

## 12. Рекомендуемый порядок экспериментов

### Этап A: без изменения модели

1. Сначала зафиксировать q98/native A/B на общей native validation и выбрать
   канонический data path.
2. OOF-калибровка gate и dynamic threshold.
3. `small_boost` sweep.
4. Отдельные квоты official/`src` negative.
5. Codec ablation.

Эти эксперименты имеют лучший баланс риска, стоимости и ожидаемого выигрыша.

### Этап B: single-model ensemble effect

1. Три seed лучшего рецепта.
2. Greedy/uniform soup с BatchNorm recalibration.
3. Повторная OOF-калибровка уже для soup.

### Этап C: взаимоисключающие изменения архитектуры

1. Сначала найти способ освободить FLOPs без значимого падения AIC.
2. Отдельно проверить edge-guided residual refinement.
3. Отдельно проверить multi-scale forensic fusion.
4. Отдельно проверить DCT-lite/reliability stream.
5. Выбрать не сумму модулей, а одну лучшую полную конфигурацию с измеренной
   стоимостью ниже 100 strict GFLOPs.

### Этап D: training-only улучшения и альтернативная модель

1. Для текущего MaxViT: `nanobanana` pseudo-labeling/pretraining без новой
   inference-ветки и distillation в ту же архитектуру.
2. Отдельный кандидат: DINOv3 ViT-S/16 + LoRA + tiny decoder вместо MaxViT.
3. Не объединять MaxViT и DINOv3 в inference ensemble.

## 13. Как принимать изменения

Эксперимент нельзя принимать по одному максимуму AIC. Для каждого кандидата
нужно сохранять:

- AIC, Dice positive и FPR official negative;
- Dice по шести диапазонам площади GT;
- median Dice и complete-miss rate;
- raw Dice/FPR до classifier gate и после него;
- bootstrap interval и устойчивость выбранных порогов;
- strict GFLOPs через `FlopCounterMode`;
- batch-1 latency полного preprocessing + model + postprocessing на H100;
- seed, split, checkpoint и все параметры запуска.

Hidden leaderboard используется только для подтверждения уже выбранного
решения, а не для настройки threshold или выбора абляций.

## 14. Что не стоит делать

- Не улучшать только FPR: его текущий вклад в отставание уже мал.
- Не запускать два backbone, TTA или прямой ensemble — это нарушит FLOPs-бюджет.
- Не использовать test для pseudo-labeling, self-training, calibration или
  model selection.
- Не добавлять внешние датасеты; допустимы только stage1 и `nanobanana`.
- Не переносить полностью SARIF, autoregressive RITA или iterative DiffIML:
  повторные/тяжёлые проходы несовместимы с ограничениями.
- Не делать агрессивную морфологию главным направлением: она не восстановит
  полностью пропущенные маленькие маски.
- Не считать `src -> q100` полным устранением JPEG shortcut без абляции.
- Не считать Lovász fine-tune лучшим до отдельной validation и hidden-проверки.
- Не складывать ожидаемые приросты или архитектурные модули из этого документа:
  каждый финальный кандидат измеряется целиком и отдельно.
- Не сравнивать q98-train и native-train на разных validation pipelines.

## 15. Основные источники

- [DINOv3 Beats Specialized Detectors: A Simple Foundation Model Baseline for Image Forensics](https://arxiv.org/abs/2604.16083)
- [DiffusionPrint: Learning Generative Fingerprints for Diffusion-Based Inpainting Localization](https://arxiv.org/abs/2604.12443)
- [M2SFormer: Multi-Spectral and Multi-Scale Transformer for Image Manipulation Localization](https://arxiv.org/abs/2506.20922)
- [Mesorch: Mining Micro- and Macro-Semantic Inconsistencies for Image Manipulation Detection](https://ojs.aaai.org/index.php/AAAI/article/view/33198)
- [Towards Modern Image Manipulation Localization: A Large-Scale Dataset and Novel Methods](https://openaccess.thecvf.com/content/CVPR2024/papers/Qu_Towards_Modern_Image_Manipulation_Localization_A_Large-Scale_Dataset_and_Novel_CVPR_2024_paper.pdf)
- [IMDL-BenCo: A Comprehensive Benchmark and Codebase for Image Manipulation Detection & Localization](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f280a398c243b5fdaa09f57ece880fc9-Abstract-Datasets_and_Benchmarks_Track.html)
- [Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time](https://proceedings.mlr.press/v162/wortsman22a.html)

Большие вычисления и скачивания для подготовки этого документа не запускались.
