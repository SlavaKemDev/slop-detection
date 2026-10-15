# Scene-paired uncertainty и диагностика выбора порогов

15 октября 2026 года. CPU-only расчёт по четырём сохранённым native stage2
VAL NPZ: RAW base EMA12, warm v5-core EMA5, matched control EMA5 и hard RGB
family MoE2 EMA6. Веса, RGB/GT-файлы, test, `.env`, сеть и GPU не использованы.
Модели, outer train/VAL split, deployment gates и submissions не изменены.

Главное наблюдение: selected MoE превосходит selected v5-core на **0.000668
AIC**, но парный 95% scene-bootstrap CI **[−0.005609, +0.006914]** включает
ноль. По этой выборке нельзя утверждать устойчивое превосходство MoE.
Threshold crossfit ниже показывает чувствительность к повторному выбору
порогов, но не оценивает качество конкурсного test и не объясняет его gap.

## Данные и воспроизведение

Во всех четырёх NPZ совпали полный порядок `img_path/group/label` с frozen
index, сетка23 и finite arrays в [0,1]. Всего **2353 rows: 1921 positives,
432 source-clean, 156 scene groups**. Каждый scene содержит оба класса.
Согласно прежнему [pixel-SHA audit](validation_uncertainty.md), 432 clean
paths представляют170 уникальных RGB; это не432 независимых наблюдения.
RGB-хеши в текущем metadata-only расчёте повторно не вычислялись. Manifest SHA256:
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.

`aic_from_stats`/`suppressed_by_gates` воспроизвели **все8 сохранённых
политик** с абсолютной ошибкой ≤1e-12 по AIC/Dice/FPR. `original` использует
сохранённые `summary.reference` gates и `keep_small_masks=False`;
`keep-small` — `best.json` и True. Повторное применение того же полного
фиксированного grid23×13/min-area0 также воспроизвело каждый saved best.
Все отрицательные строки здесь — stage2 source-clean, без примеси stage1 FPR.

| Модель / policy | Mask / cls / min-area | Dice | FPR (FA/432) | AIC [scene CI95] |
|---|---|---:|---:|---:|
| RAW original | .95 / 0 / 0 | .767898 | .050926 (22) | .848927 [.825898, .872668] |
| RAW keep-small | .60 / .90 / 0 | .784064 | .018519 (8) | .871735 [.851603, .890957] |
| CORE original | .65 / .60 / 0 | .759184 | .023148 (10) | .854372 [.828100, .877457] |
| CORE keep-small | .55 / .99 / 0 | .784310 | .004630 (2) | .877325 [.855435, .897084] |
| CONTROL original | .90 / 0 / 0 | .777140 | .046296 (20) | .856416 [.834336, .879026] |
| CONTROL keep-small | .50 / .99 / 0 | .779739 | .018519 (8) | .869055 [.846726, .888757] |
| MoE original | .90 / 0 / 0 | .785610 | .069444 (30) | .851962 [.826337, .875886] |
| MoE keep-small | .50 / .99 / 0 | .782519 | 0 (0) | .877992 [.857079, .897668] |

У selected MoE empirical FPR CI равен **[0,0]**: resampling наблюдавшихся
сцен без единого false alarm не может породить ненаблюдавшуюся ошибку.
Это вырожденный bootstrap interval, **не доказательство population FPR=0**.
Он не учитывает новые clean-сцены или иной способ получения negatives.

## Парные сравнения моделей

Одна и та же кратность scene одновременно применяется ко всем его edits и
cleans, всем моделям и обеим policy. Пороги при bootstrap фиксированы.
CI — квантили2.5/97.5% парной разницы AIC внутри draw, не разница marginal CI.

| Сравнение | ΔAIC original [CI95] | ΔAIC keep-small [CI95] |
|---|---:|---:|
| CORE − RAW | +.005445 [−.012461, +.027081] | +.005589 [−.001958, +.015829] |
| CONTROL − RAW | +.007489 [−.008226, +.025015] | −.002680 [−.014938, +.010605] |
| MoE − RAW | +.003035 [−.016911, +.022666] | +.006257 [−.002334, +.017480] |
| CORE − CONTROL | −.002044 [−.015161, +.014475] | +.008269 [−.001181, +.019007] |
| MoE − CORE | −.002410 [−.020796, +.013346] | +.000668 [−.005609, +.006914] |
| MoE − CONTROL | −.004454 [−.016999, +.006067] | +.008937 [+.001211, +.018860] |

MoE−CONTROL keep-small interval исключает ноль в этом условном сравнении,
но интервалы не корректировались на множественные сравнения. CORE−CONTROL
и MoE−CORE его включают; нельзя объявлять лучший learning recipe по малой
точечной разнице. По одному запуску также не оценивается training variance.

Для той же модели новая selected policy минус original даёт ΔAIC:
RAW +.022808 [.010679, .040260], CORE +.022953 [.013124, .034946],
CONTROL +.012639 [.002897, .024424], MoE +.026031 [.008913, .045364].
Здесь одновременно различаются keep-small flag и выбранные gates;
это не чистая оценка флага при неизменных порогах. Его отдельное свойство
pointwise dominance описано в [small-mask proof](small_mask_class_gate.md).

## Двухсторонний threshold crossfit

Заранее зафиксировано одно разбиение **только исходного VAL** по целым
scene: A, если unsigned256 `SHA256('calibration_audit42|' + group) < 2**255`,
иначе B. Это точное сравнение целого digest с0.5 полного диапазона.
Группы между половинами не пересекаются:

| Половина | Scene groups | Rows | Positives | Source-clean |
|---|---:|---:|---:|---:|
| A | 73 | 1088 | 888 | 200 |
| B | 83 | 1265 | 1033 | 232 |

Для каждой frozen модели на A перебираются **299=23×13** прежних политик
keep-small=True, min-area0, затем выбранные gates применяются только к B;
аналогично B→A. Mask grid0.05..0.95 шаг0.05 плюс .975/.99/.995/.999;
class grid0/.1/.2/.3/.4/.5/.6/.7/.8/.9/.95/.98/.99.
Tie-order сохранён из `tune_thresholds`. Epoch/weights не выбираются заново.

Ниже Dice и false-alarm bits двух held halves **соединены по всем2353
исходным строкам**, после чего рассчитан один AIC. Это не среднее двух
fold AIC и не average scene score. Последний столбец — описательная разница,
не гарантированная величина optimism или поправка для score.

| Модель | Gates выбранные A→B | Gates выбранные B→A | Full-VAL selected AIC | Crossfit Dice / FPR | Crossfit AIC | Full − crossfit |
|---|---|---|---:|---:|---:|---:|
| RAW | .60 / .99 / 0 | .50 / .90 / 0 | .871735 | .769843 / .018519 | .862874 | +.008861 |
| CORE | .55 / .99 / 0 | .55 / .98 / 0 | .877325 | .785538 / .013889 | .874471 | +.002854 |
| CONTROL | .55 / .80 / 0 | .45 / .99 / 0 | .869055 | .782501 / .037037 | .863403 | +.005653 |
| MoE | .50 / .99 / 0 | .70 / .99 / 0 | .877992 | .781794 / 0 | .877535 | +.000457 |

У CORE снижение связано с false alarms: в crossfit6/432 вместо2/432,
хотя positive Dice чуть выше. У CONTROL —16/432 вместо8/432; RAW —8/432
при снижении Dice. MoE сохраняет0 наблюдавшихся alarms в обеих половинах,
но это всё та же source-clean совокупность, без нового negative domain.
Пороги меняются между половинами; по одной deterministic partition нельзя
измерить полную неопределённость калибровки или решить, насколько помогает
выбор именно данной модели.

## Метод и границы вывода

Scene bootstrap: лексикографически отсортированные156 group ID,
`numpy.random.default_rng(42)`, **1000 draws по156 сцен с возвращением**.
При кратностях `w_g` вычисляются row-macro
`D=sum(w_g*sum_pos_dice_g)/sum(w_g*n_pos_g)` и
`F=sum(w_g*sum_clean_alarm_g)/sum(w_g*n_clean_g)`,
затем `AIC=2*D*(1-F)/(D+1-F)`. Bootstrap jointly сохраняет зависимость
между positives/cleans и корреляцию разных моделей на одной сцене.

Synthetic selfcheck сравнил engine gating/objective с direct row math,
включая строгую1% boundary, подбор полного tiny grid и неравное число строк
в scenes. Дополнительно для всех8 policies первые10 bootstrap draws
пересчитаны прямыми row weights, совпадение≤1e-12. JSON содержит все16
paired comparisons, marginal Dice/FPR/AIC CI, обе половины и их gates,
source checkpoint SHA, hashes всех входов и complete point metrics.

**Это не независимый holdout.** И checkpoints, и architecture, и hypotheses
ранее выбирались по целому исходному VAL; crossfit разделяет только текущий
этап выбора thresholds и не удаляет прошлую selection optimism. Bootstrap
также условен на уже выбранные веса/epochs/policies и не покрывает repeated
training, ненайденные зависимости между scene ID или domain shift.
Диагностика не оценивает test score и не доказывает причину val/test gap.
Она не меняет критерий выбора final model и не обновляет submission gates.

Private one-off:
`artifacts/final-metrics/validation-calibration-diagnostics.py`;
числовой proof:
`artifacts/final-metrics/validation-calibration-diagnostics.json`.
Оба ignored; production source не изменён. Сырые metadata взяты только из
`artifacts/experiments/{maxvit-576-fusion-posdice,maxvit-576-fusion-posdice-warm-v5-core,maxvit-576-fusion-posdice-warm-control,maxvit-576-fusion-posdice-warm-moe}-small-mask-gate/`
и frozen train index. Никакие test/public наблюдения в расчёт не включены.
