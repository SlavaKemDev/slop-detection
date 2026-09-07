# Решение v6: hard-routed Mixture of Experts

## Наследование v5

Сохраняются доказавшие полезность части лучшего v5:

- native RGB без предварительного JPEG cache;
- augmentation canvas 1024;
- MaxViT-T при 576×576;
- отдельный ненормализованный forensic view 576×576;
- SRM + Bayar признаки с fusion в последний decoder stage;
- soft masks, BCE + Dice + Lovász, deep supervision и boundary loss;
- group-disjoint train/calibration/holdout и FPR только по official `stage1_neg`;
- EMA и точный resize вероятностей до native resolution перед threshold.

Полный v5 checkpoint перенести нельзя: decoder channels изменены с
`(128,64,32,16,8)` на `(64,32,16,8,8)`, image-classification head удалена из
экспертов, а решение теперь содержит отдельный router. Энкодеры можно
инициализировать стандартными ImageNet weights, но все task-specific веса
обучаются заново.

## Router

Router — компактная ConvNeXt-подобная CNN:

- входной RGB tensor 576 уменьшается внутри модели до 352;
- widths `(64,128,256,384)`;
- depths `(2,2,3,3)`;
- depthwise 7×7 и expanded pointwise blocks;
- три logits: `clean`, `subtle`, `obvious`.

GT route строится по image label и площади GT:

- negative → `clean`;
- positive с площадью `<8%` → `subtle`;
- positive с площадью `>=8%` → `obvious`.

Loss состоит из weighted three-class CE и дополнительного hierarchical BCE для
`clean` против `fake`. Положительные примеры получают повышенный вес, потому что
ошибка `positive -> clean` полностью обнуляет Dice изображения.

## Эксперты

Оба эксперта имеют одинаковый вычислительный граф и разные независимо обученные
веса. Каждый — v5-derived MaxViT-T + slim UNet + forensic branch без встроенного
image classifier.

- subtle train: все negative и positive с площадью до 12%;
- obvious train: все negative и positive с площадью от 4%;
- calibration для каждого эксперта остаётся полным и не фильтруется;
- перекрытие 4–12% защищает от неточной маршрутизации около 8%.

Router обучается первым и сохраняет свои решения на calibration split. При
выборе checkpoint эксперта используются только positive, которые frozen router
фактически отправил этому эксперту. GT-area route остаётся обучающим prior для
специализации, но больше не изображает идеальный router при model selection.

## Calibration и holdout

После фиксации трёх моделей `aic.calibrate_moe` один раз считает на calibration
counterfactual outputs обоих экспертов. Это допустимый offline dense pass: он не
является deployed inference. Coordinate search максимизирует полный AIC по шести
параметрам: двум router thresholds, двум pixel thresholds и двум min-area.

Выбранная policy сохраняется в `deployment.json`. `aic.eval_moe` не подбирает на
holdout ни одного значения и исполняет реальный top-1 route. Predictor обязан
читать тот же `deployment.json`; resize, route-specific threshold и min-area
реализованы одной общей функцией.

## Инференс

Router всегда исполняется первым. Если `P(fake)` ниже `fake_threshold`, сразу
возвращается пустая mask logit map. Иначе нормированные вероятности `subtle` и
`obvious` выбирают ровно один эксперт. Второй эксперт не исполняется.

Для resource validation предусмотрен `forced_route`, но submission predictor его
не использует. Holdout через `aic.eval_moe` проходит тот же hard-routed graph и
тот же native-resolution postprocessing, что и submission.

## Ресурсный контракт

Ветка использует внутренний лимит 98 strict GFLOPs. Текущие измерения:

- router: 5.001294336;
- expert: 92.706726464;
- любой expert route: 97.708020800;
- запас до 100: 2.291979200 GFLOPs.

Проверяется каждый путь отдельно, batch=1. Изменение размеров, depths, decoder
channels или forensic graph должно сопровождаться повторным запуском
`python -m aic.moe_flops`; тест падает при выходе за диапазон эксперта 90–95,
router 4.9–10 или общего маршрута 98 GFLOPs.
