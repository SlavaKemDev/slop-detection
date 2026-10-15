# Ошибки текущих frozen-политик на stage2 validation

15 октября 2026, CPU-only. **Основная слабость — GT<1%, особенно PS**: у выбранного
MoE Dice 0.539400 против 0.942748 на GT≥5%; tiny PS —0.438198.
На tiny-поднаборе MoE уступает RAW и v5-core. Его лучший AIC связан с меньшим
FPR на этой VAL, а не с улучшением Dice во всех размерах/семействах.
Это описание разрешённой train-validation, не вывод о конкурсном test или причина его gap.

Использованы четыре локальных `*-small-mask-gate/validation_stats.npz`,
их `best.json`/`summary.json` и `artifacts/final-data/index.csv`; для clean-копий —
прежний pixel-SHA CSV, для агрегатов router — сохранённая history. Ни RGB, ни GT-файлы,
веса, test, сеть, GPU или `.env` не читались. Прежние helpers
`aic.engine.aic_from_stats` и `suppressed_by_gates` переиспользованы вместе с
формулой per-row vectors из [существующей диагностики](validation_calibration_diagnostics.md).
Новые пороги не перебирались, метки и submission не менялись.

Manifest SHA256:
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
Все четыре NPZ конечны и имеют тот же порядок `img_path/group/label`: **2353 rows,
1921 positives, 432 source-clean, 156 scene groups**. Все 8 сохранённых original/selected
AIC/Dice/FPR воспроизведены с ошибкой≤1e-12. Ниже Dice — среднее по edit-строкам,
а не среднее по сценам или семействам. Повторные варианты одной сцены зависимы.

RAW=`maxvit-576-fusion-posdice` EMA12; CORE=`…-warm-v5-core` EMA5;
CONTROL=`…-warm-control` EMA5; MoE=`…-warm-moe` EMA6. Все выбранные policies
имеют `keep_small_masks=True`, min-area0; экспортированные веса — EMA этих родителей.

| Policy | Mask / cls | Dice positives | FPR source-clean | FA rows /432 | AIC |
|---|---|---:|---:|---:|---:|
| RAW | 0.6 / 0.9 | 0.784063770 | 0.018518519 | 8 | 0.871735312449 |
| CORE | 0.55 / 0.99 | 0.784309740 | 0.004629630 | 2 | 0.877324719054 |
| CONTROL | 0.5 / 0.99 | 0.779738579 | 0.018518519 | 8 | 0.869055483883 |
| MoE | 0.5 / 0.99 | 0.782519208 | 0.000000000 | 0 | 0.877992454978 |

Источник семейств — **`index.source`**, созданный
`scripts/prepare_final_data.py::source_family(chng_img_path, stage)` по train-пути:
`flux1filldev`, затем `flux1dev`, затем `_ps_`. Для всех 1921 positives поле
повторно сверено с этим helper. Это metadata редактора, не predicted router route.
Все три семейства представлены в TRAIN; таблицы ниже относятся к seen-family VAL.

Источник GT-размера — **`index.area_frac`** из `mask_info`: доля native GT pixels
`>128` в первом канале маски при подготовке данных. GT заново не загружался.
Использованы ровно прежние интервалы из `aic/train.py`: `[0,.01)`, `[.01,.05)`,
`[.05,1.01)`. Это площадь **GT**, а gate использует площадь **предсказания**.
Native Dice уже рассчитан в сохранённом NPZ после native resize вероятностей
перед threshold; новых forward не было, lineage весов взят только из metadata.

| GT area / family | Positive rows | Scenes | RAW Dice | CORE Dice | CONTROL Dice | MoE Dice |
|---|---:|---:|---:|---:|---:|---:|
| Все positives | 1921 | 156 | 0.784064 | 0.784310 | 0.779739 | 0.782519 |
| GT<1% | 538 | 54 | 0.552458 | 0.548885 | 0.530465 | 0.539400 |
| GT1–5% | 924 | 83 | 0.842423 | 0.843504 | 0.844227 | 0.844482 |
| GT≥5% | 459 | 48 | 0.938050 | 0.941091 | 0.942097 | 0.942748 |
| PS | 646 | 156 | 0.756908 | 0.750538 | 0.747699 | 0.748269 |
| FLUX dev | 648 | 156 | 0.768649 | 0.772807 | 0.768946 | 0.772045 |
| FLUX fill | 627 | 156 | 0.827974 | 0.830993 | 0.823903 | 0.828632 |

538/1921 edits (**28.01%**) относятся к GT<1%. Эти строки представляют 54 сцены
и 120 физических GT-путей; всего positives используют 432 GT-пути. Scene counts
между bins и семействами пересекаются и не должны складываться.

У MoE **126/538 tiny rows имеют Dice0 (23.42%)**, против 4/459 для GT≥5%.
На tiny PS Dice0 у 61/180 rows (33.89%): 11 из них подавлены class gate,
остальные 50 не имеют пересечения с GT/дают пустую маску при сохранённом пороге.
Без pixel probability maps/RGB это не позволяет различить пустую маску и ошибочную локализацию;
подавление gate также не означает, что исходная маска была корректна.

| Family × GT area | Rows / scenes | RAW | CORE | CONTROL | MoE |
|---|---:|---:|---:|---:|---:|
| PS, <1% | 180 / 54 | 0.462036 | 0.448857 | 0.436980 | 0.438198 |
| PS, 1–5% | 312 / 83 | 0.832800 | 0.828741 | 0.827366 | 0.827195 |
| PS, ≥5% | 154 / 48 | 0.947806 | 0.944715 | 0.949473 | 0.950790 |
| FLUX dev, <1% | 180 / 54 | 0.538841 | 0.542487 | 0.516943 | 0.535321 |
| FLUX dev, 1–5% | 312 / 83 | 0.826990 | 0.829434 | 0.836365 | 0.832554 |
| FLUX dev, ≥5% | 156 / 48 | 0.917132 | 0.925307 | 0.924882 | 0.924169 |
| FLUX fill, <1% | 178 / 54 | 0.657666 | 0.656508 | 0.638673 | 0.645863 |
| FLUX fill, 1–5% | 300 / 83 | 0.868482 | 0.873492 | 0.869937 | 0.874865 |
| FLUX fill, ≥5% | 149 / 48 | 0.949867 | 0.953870 | 0.952496 | 0.953888 |

PS хуже по общей Dice, а tiny PS — самый слабый из 9 cells у всех четырёх моделей.
У MoE tiny PS 0.438198 ниже RAW 0.462036; tiny FLUX dev 0.535321 ниже CORE 0.542487;
tiny FLUX fill 0.645863 ниже RAW 0.657666. На крупных правках MoE близок к 0.94–0.95,
кроме FLUX dev 0.924169. Описательные разницы не имеют отдельных CI и не доказывают
причинный эффект генератора: маски/варианты внутри сцен зависимы.

Чтобы отделить **gate от модели**, ниже меняется только bool `keep_small_masks`
False→True при **тех же выбранных mask/cls/min-area** каждой строки первой таблицы.
Это контрфактический replay cached stats, не новая выбранная политика. Все negative
false-alarm bits остаются точно одинаковыми. ΔDice — эффект одного postprocess flag.

| Model | Dice False→True | ΔDice all | ΔDice GT<1% | ΔDice GT1–5% | ΔDice GT≥5% |
|---|---|---:|---:|---:|---:|
| RAW | 0.731858→0.784064 | +0.052205 | +0.154142 | +0.018410 | +0.000757 |
| CORE | 0.722102→0.784310 | +0.062208 | +0.186322 | +0.020636 | +0.000419 |
| CONTROL | 0.726345→0.779739 | +0.053393 | +0.163085 | +0.016049 | +0.000000 |
| MoE | 0.725502→0.782519 | +0.057017 | +0.171649 | +0.018596 | +0.000000 |

Таким образом, часть высокой selected Dice получена сохранением малых candidate masks,
а не новым обучением/router. При старых **общих** gates 0.9/0/0 и False у MoE/control
Dice 0.785610/0.777140: Δ +0.008470; tiny +0.017619, medium +0.005026, large +0.004681.
Здесь gate совпадает, поэтому разница относится к уже обученным моделям, однако это
не изолированный router effect: control EMA5 и MoE EMA6, один seed, дополнительные
голова/router CE и совместная оптимизация различаются. У selected MoE Dice ниже CORE
на 0.001791, но FPR 0 вместо 2/432 даёт AIC выше лишь на 0.000668.
[Парный scene CI](validation_calibration_diagnostics.md) этой ΔAIC включает 0.

В cached NPZ **нет per-image predicted routes, logits обеих голов или forced-head Dice**.
Поэтому нельзя измерить ошибки router по этим cells или вычислить oracle-route benefit.
Существующая history MoE6 сообщает router accuracy 0.928072 по 2433 известным positive
VAL rows **включая stage1**, а route fractions 0.562426/0.437574 — по всем 3364 VAL rows.
Эти агрегаты не являются stage2-only качеством router и не заменяют per-image анализ.

Clean FPR первой таблицы относится к **432 physical originals /170 pixel-SHA /156 scenes**.
Числа повторно проверены join по прежнему `original_hashes.csv`, без чтения RGB.
Он row-weighted: clean-копии зависимы; источники clean — предоставленные originals,
а не независимый набор иных чистых фото. Ноль MoE — 0/432 наблюдавшихся alarms,
не population FPR 0. Official stage1 negatives не входят в этот stage2 objective.

Peer context отдельно от наших результатов: безопасное TRAIN-heldout observation seq16,
UUID `56927f0b-3cd3-455d-8dfa-7a9886e8cd2f`, task `aiijc-qual`, прочитано root через
node_repl в 16:04 UTC. В чужом протоколе без PS в TRAIN сообщено PS Dice 0.638 против 0.788
с PS. Split/ancestry не проверены; веса/маски не использованы. Это лишь контекст гипотезы
unseen-family generalization. Наши seen-family таблицы её не проверяют, не доказывают
test shift и не служат поводом менять пороги. Для этого аудита иные peer observations
не читались; смешанные с конкурсным test записи исключены из источников.

Точный JSON с counts rows/scenes/GT paths, per-cell Dice, gate replay, lineage и SHA входов:
`artifacts/final-metrics/current-validation-errors.json` (ignored, около 47KB).
Одноразовый скрипт `/tmp/slava_current_validation_errors.py`; production code не изменён.
Подбор epochs/architecture/gates на одном holdout сохраняет selection optimism; этот
аудит не является новым независимым тестом и не меняет текущий выбранный checkpoint.
