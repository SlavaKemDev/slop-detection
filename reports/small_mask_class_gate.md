# Class gate сохраняет маски строго меньше порога false alarm

15 октября 2026 проверена фиксированная policy, выведенная из определения
AIC: classification gate не должен обнулять candidate binary mask, площадь
которой строго меньше1%. Такой candidate не создаёт false alarm на negative,
а его сохранение вместо пустой маски не уменьшает Dice ни одного positive.
Граница взята из `FPR_AREA_THRESHOLD`, без подбора нового параметра.

Для candidate area `a`, classification probability `c`, сохранённых
thresholds `ct` и `ma`:

```text
legacy_suppressed = (c < ct) OR (a < ma)
new_suppressed    = ((c < ct) AND (a >= FPR_AREA_THRESHOLD)) OR (a < ma)
```

Min-area gate не меняется. При одинаковых gates новый вариант может только
сохранить дополнительные маски с `a < 0.01`. Их Dice неотрицателен; negative
false-alarm bit остаётся False. Все маски с `a >= 0.01`, включая **ровно1%**, проходят
прежний class gate. Следовательно, каждый positive Dice не уменьшается,
каждый negative alarm bit сохраняется, а AIC не уменьшается при тех же gates.
После повторного выбора gates это утверждение относится к каждой сравниваемой
паре одинаковых gates, а не к каждому изображению между двумя разными best.

## Проверка cached RAW VAL, без нового инференса

Единственные prediction statistics —
`artifacts/experiments/maxvit-576-fusion-posdice-threshold-tail/validation_stats.npz`:
2353 stage2 VAL rows, из них1921 positive и432 clean,156 scene groups.
NPZ содержит **пять**, а не23 mask thresholds:
`[.95,.975,.99,.995,.999]`. Другие columns не восстанавливались и не
вычислялись новым forward. Class grid — прежние13 значений
`[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.98,.99]`, min-area grid —
`[0,.0001,.0005]`. Проверены все **195** сочетаний. Existing old best
воспроизведён точно, максимальная ошибка metrics/gates — **0**.

| Политика | Mask / class / min-area | AIC | Dice positives | FPR negatives |
|---|---|---:|---:|---:|
| Legacy best | .95 / 0 / 0 | 0.8489271396621427 | 0.7678980238813498 | 22/432 =0.05092592592592592 |
| Legacy при новых gates | .95 / .9 / 0 | 0.8339214524451599 | 0.7224269998615080 | 6/432 =0.013888888888888888 |
| Новая policy best | .95 / .9 / 0 | **0.8619208081186830** | 0.7655125671166989 | 6/432 =0.013888888888888888 |

Прирост выбранного AIC — **0.012993668456540264**. При старом best class0
policy ничего не меняет. Новая возможность сохранять маленькие candidate
маски позволяет выбрать более высокий class gate и убрать крупные false
alarms, потеряв немного общего Dice относительно legacy best.
Это результат только данного RAW parent, **не v5-core checkpoint**.

Во всех195 сочетаниях у каждого positive Dice нового варианта ≥ прежнего;
у всех432 negatives false-alarm flags побитно совпали. При одинаковых
gates .95/.9/0 Dice строго вырос у **173** positives; ухудшений нет.
Дополнительно сохранены221 непустая positive и170 negative candidate masks;
не все positive имеют ненулевое пересечение с GT. FPR от этого не изменился.

Metadata подгрупп взята только из frozen train index и точно выровнена по
`img_path`, group и label. Ни изображения, ни GT-файлы не читались.
Сравнение ниже — **одинаковые gates .95/.9/0**:

| Positive подгруппа | Rows | Legacy Dice | Новая policy Dice | Изменение |
|---|---:|---:|---:|---:|
| GT <1% | 538 | 0.393344428 | 0.522263519 | +0.128919092 |
| GT 1–5% | 924 | 0.812673236 | 0.827096672 | +0.014423436 |
| GT ≥5% | 459 | 0.926476894 | 0.926654777 | +0.000177883 |
| flux1dev | 648 | 0.695414614 | 0.751883847 | +0.056469233 |
| flux1filldev | 627 | 0.788119980 | 0.813085362 | +0.024965382 |
| ps | 646 | 0.685762182 | 0.733009886 | +0.047247704 |

Дополнительный RAW контроль .95/.6/0: AIC0.8397006662470464 →
0.8541826663358006; FPR остаётся16/432, Dice0.7444134026217327 →
0.7674844361520865. Это тоже RAW statistics; перенос результата на другой
checkpoint или v5 loss не заявляется.

## Реализация границы и проверки

Shared `suppressed_by_gates` сохраняет исходные scalar/array comparisons
и dtype, **без float cast**. `keep_small_masks=False` оставляет legacy
операции и результаты по умолчанию. Flag принимает только Python bool.
`aic_from_stats` и `tune_thresholds` имеют новый optional argument после
`neg_kinds`; legacy return dictionaries и strict-first tie order сохранены.
Текущие обучения не получают новый flag автоматически.

Cached native areas имеют dtype float64. В них нет candidate ровно0.01,
поэтому boundary отдельно проверена синтетически: `nextafter` ниже/выше и
представление самой0.01 для **float32 и float64**, включая scalar calls.
Candidate на границе не обходит failing class gate; comparison совпадает
с тем, которым определяется FPR в том же dtype. В частности, представление
0.01 в float32 нельзя сначала переводить в Python float и сравнивать иначе.
Также проверены native binary masks99/100/101 пиксель из10000, неизменность
min-area gate, strict bool validation, legacy bit-exact metrics/dicts,
pointwise dominance на binary masks, independent brute-force grid и ties.
Пять новых tests и три существующих expert-threshold tests прошли.

Ignored evidence:
`artifacts/final-metrics/maxvit-576-raw-small-mask-class-gate-proof.json`.
Тот же result подтверждён новым shared engine API, не только temporary
NumPy-пересчётом. NPZ SHA256:
`11ed493fdbee655ca5f4a3d9973d5643f95d769cd970fbeb81d92f8ca0317ea1`;
manifest SHA256:
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.

Нового обучения, GPU, downloads, model weights, test RGB/GT или test tuning
для проверки не было. Измеренный выигрыш выбран на прежнем holdout;
повторный выбор политик сохраняет selection optimism. Математическая
dominance при фиксированных gates не подтверждает величину выигрыша на
другом распределении, перенос выбранных thresholds или50ms на H100.

## Frozen-калибровка и воспроизведение

Новая policy включается только явно: `args.keep_small_masks=True` в
экспортированном checkpoint. Отсутствующий flag сохраняет старое поведение;
не-boolean отклоняется. Predict, benchmark и validation используют общий
helper после native resize и бинаризации. Дополнительного model forward нет.
Текущие train run не получают flag и продолжают прежний выбор checkpoint.

После завершения трёх warm run на том же сервере проверены четыре обученных
best: base16, v5-core, matched control и MoE2. Каждый откалиброван независимо
на прежней stage2 VAL; затем создан один best ZIP. Команды уже выполнены;
повтор требует **новых** output paths, существующие результаты защищены:

```bash
bash scripts/run_comet.sh scripts/evaluate_final_thresholds.py \
  --checkpoint /workspace/final-runs/maxvit-576-fusion-posdice-warm-v5-core/best.pth \
  --index /workspace/final-data/index.csv --data /workspace/final-data \
  --out /workspace/final-runs/maxvit-576-fusion-posdice-warm-v5-core-small-mask-gate \
  --keep-small-masks
bash scripts/prepare_final_submission.sh \
  /workspace/final-runs/maxvit-576-fusion-posdice-warm-v5-core-small-mask-gate \
  maxvit-576-fusion-posdice-warm-v5-core-small-mask-gate
```

Только opt-in режим использует23 mask thresholds: прежние0.05…0.95
с шагом0.05 и хвост0.975/0.99/0.995/0.999. Class grid прежний, min-area0;
saved parent gates отдельно проверяются без изменений. Legacy-reference
того же forward должен повторить parent AIC с допуском0.002, иначе export
не выполняется. `policy_reference` показывает эффект нового правила при
тех же gates; окончательный best выбирается между ним и новым grid.
Измеренные выше0.86192 относятся только к первоначальному cached grid из
пяти thresholds; результаты полного23-column прогона приведены ниже.

Opt-in также принимает завершённые scalar MoE2 и self-contained dual ROI
на том же frozen manifest. Для ROI собираются совместные native statistics:
один A448 и один B384 forward, classifier только A, окно выбирается по RGB
prediction. Экспорт сохраняет embedded A и warm initialization B, поэтому
исходные файлы A/P не нужны. Legacy tail, неполные bundles, per-expert
threshold pairs и вложенная повторная калибровка не смешиваются с этим путём.
Экспорт содержит выбранные EMA-derived deployment weights в `model`,
`ema=None`; epoch — anchor обученного parent, нового обучения нет.
Суммы CNN FLOPs сохраняются: single/MoE93.0053, ROI89.2271 GFLOPs.

Общий CPU smoke после интеграции: **188 tests,184 PASS и4 CUDA skip**;
synthetic cases не скачивали реальные данные/веса. Независимый review
проверил legacy parity, strict1% boundary, native scalar/routed/ROI replay,
ровно2 ROI forward, self-contained export и original-reference guard.

Все GPU-проверки выполняются последовательно с обучением и логируются
в Comet `aiijc26-slava-stage2-eda-moe`. Test читается лишь после фиксации
весов и gates для подготовки ZIP; его содержание не выбирает policy.

## Завершённая native-калибровка: 15 октября, 15:44 UTC

Все четыре original-reference точно воспроизвели saved parent AIC:
**replay delta0**. Во всех NPZ2353×23 совпали порядок img/group/label с frozen
manifest и finite arrays; независимый пересчёт всех сохранённых metric records
и23 threshold rows совпал до1e-14. Все четыре ZIP скачаны на Mac и прошли
source/local SHA, CSV coverage/order,1890 PNG L/0–255 и native geometry checks.

| Frozen parent | Original AIC | Keep-small AIC | Dice | FPR | Mask / cls / min-area |
|---|---:|---:|---:|---:|---|
| Base16 EMA12 | .848927 | .871735 | .784064 | 8/432 | .60 / .90 / 0 |
| V5-core EMA5 | .854372 | .877325 | .784310 | 2/432 | .55 / .99 / 0 |
| Control EMA5 | .856416 | .869055 | .779739 | 8/432 | .50 / .99 / 0 |
| Hard RGB MoE2 EMA6 | .851962 | .877992 | .782519 | 0/432 | .50 / .99 / 0 |

У v5-core отдельный `policy_reference` при исходных gates .65/.6/0:
AIC **.868117**, Dice **.781165**, FPR прежний10/432. Это прямой эффект
нового правила при неизменных порогах. Полные best выше включают также подбор
gates на прежней VAL; эти два эффекта нельзя смешивать.

Текущий максимум MoE−v5 составляет только+.000668 AIC. Его условный paired
scene CI95 **[−.005609,+.006914]** включает0; подтверждённого превосходства
нет. Нулевой observed FPR MoE также не доказывает нулевой FPR вне данных.
[Scene-bootstrap и threshold-crossfit](validation_calibration_diagnostics.md)
описывают зависимые clean-примеры и ограничения повторного выбора.
Это train-validation результаты, качество конкурсного test неизвестно.

Файлы лежат в `artifacts/experiments/<parent>-small-mask-gate/`:
`best.json`, `summary.json`, `validation_stats.npz`,
`validation_npz_verification.json`, ZIP и proof коллектора.
ROI ещё обучается; его joint policy этим sweep не оценена.
