# Обучаемый native ROI: warm EMA576 → фиксированные A448 + B384

Статус 15 октября 2026, 20:32:42 UTC: **A448 и B384 завершили по6/6 эпох**,
ROI operator завершился exit0. У A best=last6, у B **best1 и last6**.
Итоговый выбранный A448+B384 даёт AIC **0.8783972196300925**,
Dice0.7918974755501476, FPR6/432=0.013888888888888888, gates0.9/0/0,
tiny Dice0.5537479162501779. Native small-mask calibration23×13/min0
выбрала **ровно те же gates и метрики**, gain0. Все1890 decoded масок и
CSV двух финальных ZIP совпали точно. ZIP создавались после полного6-epoch
обучения, не на каждой эпохе. Конкурсного test-score у этого решения пока нет.

В первом запуске epoch2 обучение прервал guard нечислового градиента.
Защищённые checkpoint epoch1 проверены, затем исходный BF16/NHWC run
возобновлён. До полной history1..6 повторного прерывания по non-finite guard
не было. **Причина исходного сбоя не установлена**; успешное завершение и
ограниченная диагностика ниже не доказывают численного исправления.

Перед восстановлением в 16:42 UTC серверная CPU-проверка подтвердила конечность
628 tensors model, 628 EMA, 1476 Adam и 628 embedded-A tensors. Все 492 вторых
момента Adam неотрицательны; минимум BN variance raw/EMA —1.6662e-5/1.7469e-5.
Минимальный модуль Bayar denominator raw/EMA —0.722145/0.722223, поэтому
близкий к нулю знаменатель у сохранённого checkpoint не подтверждён.
Полные best1/last1 по617148990 bytes и metadata защищены в серверной
`recovery-epoch1/`, source SHA не изменились. Тогда на Mac перенесён только JSON
`artifacts/final-metrics/roi-failure-epoch1-preflight.json`, без B weights/RGB.
Это проверка сохранённого состояния, не воспроизведение неудачного backward.

TRAIN-only диагностика из защищённого last1 завершилась 15 октября в17:00:31 UTC:
raw/restored Adam, raw/fresh Adam и EMA/fresh Adam прошли **по64 шага**
с native crop384, batch8 и исходным BF16/NHWC без нечисловых значений.
Новый loader не восстанавливает RNG прерванных persistent workers, поэтому
редкий epoch2 сбой этим не опровергнут. Failure capture не возник; сравнения
FP32/NCHW/FP32-BN на том же проблемном batch не выполнялись, оснований менять
precision пока нет. JSON сохранён в
`artifacts/final-metrics/roi384-e1-capture64-diagnostic.json`,
[Comet диагностики](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/58ec8d7d418d44bc92c7696dee110d27).

Продолжение использовало неизменённые BF16, fold, model/EMA/Adam/scheduler из
immutable `recovery-epoch1/last.pth`. Опциональный `--capture-training-failure`
до forward копирует только persistent buffers и RNG; при ошибке clipping до
optimizer step сохраняет на сервере materialized TRAIN batch и параметры с
pre-forward buffers. Состояние совместимо с диагностическим replay; source
checkpoint args/SHA и runtime epoch/args записываются отдельно. Capture не
публикуется в Comet и не переносится на Mac. По умолчанию путь обучения прежний.
Это сбор доказательств при повторении ошибки, не установленное исправление.

## Полная B history и выбранная joint policy

| B epoch | Joint stage2 AIC | Positive Dice | FPR /432 | GT<1% Dice |
|---|---:|---:|---:|---:|
| 1, best | **0.878397220** | 0.791897476 | 6/432 | 0.553748 |
| 2 | 0.869170579 | 0.795186873 | 18/432 | 0.554347 |
| 3 | 0.865677460 | 0.792527662 | 20/432 | 0.559312 |
| 4 | 0.861485104 | 0.782415008 | 18/432 | 0.558686 |
| 5 | 0.860957741 | 0.801046153 | 30/432 | 0.572348 |
| 6, last | 0.863245700 | 0.801583571 | 28/432 | 0.573147 |

После epoch1 основной AIC ниже, хотя к epoch6 Dice вырос примерно на0.009686,
tiny Dice на0.019399. Одновременно source-clean FPR вырос с6 до28 false alarms.
Это ухудшение выбранного joint legacy-objective, а не равномерное ухудшение
локализации. Каждая строка использует собственные выбранные VAL gates;
поздние checkpoints не выбирались по keep-small policy. Проведённая calibration
относится только к фактическому raw best1; она не доказывает, что best1 также
лучший среди всех эпох при ином deployment gate.

Отдельный frozen endpoint experiment **завершён** после focus:
`maxvit-384-roi-native-fine-last6-small-mask-gate`. Explicit
`evaluate_final_thresholds.py --keep-small-masks --completed-last` принимает
только завершённый six-epoch ROI `last.pth` с совпадающими полными histories 1..6
и финальными metrics. Полный fold 2353, embedded A, фиксированная сетка
23×13/min0 и replay исходных gates оставались обязательными.
Default best-parent guard не ослаблен; нового обучения
или sweep по эпохам нет. Metadata подтверждает
`anchor_semantics=completed_last_epoch`, parent epoch 6, source EMA,
прежний best epoch 1 / AIC 0.8783972196300925 и фактический raw-last SHA
`c71667b0bcee0a2874a69b9e810d7f4b8ddb68b39463c8ca1bf68b65c5657fab`.

Last6 calibration выбрала gates **0.85 / 0.2 / 0**, keep-small=True:
AIC **0.8743723589367567**, Dice 0.791353148573546, FPR **10/432**.
Это на 0.0111266588 выше legacy last6, но ниже raw best1 (0.8783972196)
и завершённого focus (0.8865790541). Endpoint не заменяет выбранный focus.
Таким образом, отдельная проверка last6 была содержательной, но не улучшила
лучшее решение. Параметры выбирались только на прежнем stage2 train-validation.

[Comet last6 calibration](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/71ded0fb04734a17a74801f958f8d138).
Единственный ZIP после завершения оценки сохранён локально: **4415342 bytes**,
SHA256 `b74534bba9896ce14227e4bc2cf9c9607a89d5ff49d06232e4e981469c01c2db`.
Source/local SHA и bytes всех 8 small artifacts проверены; все 1890 PNG,
CSV coverage/order и native sizes подтверждены collector. Cached NPZ 2353×23
finite, точный порядок совпал с manifest 2cda35ff…; CPU replay AIC/Dice/FPR
дал **нулевую ошибку**, proof — `cpu_metric_replay.json` в run directory.
Frozen endpoint weights как худший вариант не скачивались; trained best/last
ROI отдельно сохранены root. Дополнительного test feedback не использовали.

[Comet B training](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/4ceb2c31300c428aa6d52f417de914c1),
[Comet frozen best1 calibration](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/f410bc0296f34fb89feac89492aa2915).

Оба завершённых output сохранены в `artifacts/experiments/`:

| Run | ZIP bytes | ZIP SHA256 |
|---|---:|---|
| `maxvit-384-roi-native-fine` | 4057646 | `952d6cf10bd0157e98a4808654b3e437232593681a693bc2cf294e0310394dfa` |
| `maxvit-384-roi-native-fine-small-mask-gate` | 4057646 | `058d8e86f8b92a0b9ede670b0a77862bd1928bec8ca7e46de046342cd3a43b06` |

Source/local SHA и bytes всех скачанных JSON/NPZ/ZIP проверены. Полная history1..6,
best1, native-size server proof, все1890 PNG L/0–255 и CSV coverage/order
подтверждены collector; размеры локально совпали с verified baseline.
`raw_cal_reproduction_verification.json` в calibrated run подтверждает1890/1890
decoded masks и byte-exact CSV. Разные ZIP SHA не означают разные предикты.
Веса этим сборщиком не скачивались; за их отдельное сохранение отвечает root.

Cached calibrated NPZ2353×23 finite, порядок rows/groups/labels точно совпал с
manifest2cda35ff…; AIC/Dice/FPR воспроизведены с нулевой ошибкой. На тех же
1921 edits /432 clean /156 сцен:

| Stage2 VAL cohort | Positive rows | Scenes | Dice | Dice0 rows |
|---|---:|---:|---:|---:|
| GT<1% | 538 | 54 | 0.553748 | 149 |
| GT1–5% | 924 | 83 | 0.868398 | 45 |
| GT≥5% | 459 | 48 | 0.917034 | 2 |
| PS | 646 | 156 | 0.782954 | 78 |
| FLUX dev | 648 | 156 | 0.767158 | 72 |
| FLUX fill | 627 | 156 | 0.826681 | 46 |

Tiny PS Dice0.519976, tiny FLUX dev0.503480, tiny FLUX fill0.638732.
GT-area/family взяты из frozen TRAIN-validation index, не predicted routes.
Rows одной сцены зависимы; это описательные subgroup metrics без отдельных CI.
Точный private proof — `artifacts/final-metrics/roi-completed-validation-audit.json`,
SHA256 `923250a9d8bc0431af83a9ec454440709cf11159cfec5cc76e37f406182a0212`.
RGB/GT pixels и веса для этого CPU-аудита не читались; test predictions открывались
только для проверки точного воспроизведения/формата, не выбора параметров.

| A448, native stage2 VAL | Значение |
|---|---:|
| AIC, best/last6 | **0.7721093067698639** |
| Dice positives | 0.6824509304816755 |
| FPR source-clean | 0.1111111111111111 |
| Dice, GT<1% | 0.36901679303465657 |
| Mask / class / min-area | 0.9 / 0 / 0 |

[Comet A448](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/bdc216484c434a1da5699a9cdb85c767).
Все 9 малых source-файлов/ZIP скачаны в
`artifacts/experiments/maxvit-448-roi-coarse/`: SHA/bytes, полная history1..6
и actual best6 проверены. ZIP **3 771 206 bytes**, SHA256
`b8eabf6acf82d3e21759f1b3e7a3a92c8f8b1b5fedda3258a2954c5cb933a015`.
CSV coverage/order и 1890 PNG L, только 0/255, проверены локально;
серверная native-size validation подтверждена, все размеры совпали с
проверенным baseline. Proof — `maxvit_collection_verification.json`.
Отдельный checkpoint A на Mac не скачивался; его веса встроены в сохранённые
best/last B bundles. Серверный best SHA256 A из проверенного Comet sidecar:
`0b92496146f0775897203bdd1c703db7a73f7386815f1f2789717115efa4275e`.

Actual `initial.json` подтверждает `maxvit576_ema_to_roi`, parent EMA12 из
16 эпох, SHA `eec0137d859d7ffc301a9fc9c2d079e7811b882df07c4ec59a2ecbaec72db9e3`,
source576→target448, 22 resized bias tables и прежний manifest2cda35ff….
`validation_semantics=geometry_changed_no_parent_AIC_replay`: равенство с
parent при смене геометрии не заявлялось. A448 после шести эпох ниже выбранного
576-parent (AIC0.8489271396621427) и прежней frozen MoE policy (AIC0.8779924549775528).
Различаются геометрия и дообученные веса; это не изолированная оценка эффекта
разрешения. A отдельно не заменяет joint B policy; полное B-обучение завершено выше.

Фиксированный двухмодельный рецепт запущен после завершения трёх warm follow-ups
v5-core → single-control → MoE и четырёх frozen-калибровок. Цель — дать
fine-модели нативные пиксели небольшой области, сохранив контекст coarse-модели
и лимит вычислений. Размеры, sampling и обучение фиксировались до оценки VAL.
Прежний posthoc B4 ROI с одним backbone в двух проходах не переносится в этот рецепт.

`bash scripts/train_final_native_roi.sh` запускает последовательно:

- `maxvit-448-roi-coarse` — A: полный RGB, input448, обычная native VAL;
- `maxvit-384-roi-native-fine` — B: native crop до resize/аугментаций,
  input384, совместная native VAL с замороженным лучшим EMA модели A.

Обе модели — single-head `tu-maxvit_tiny_tf_512.in1k`, UNet
`(64,32,16,8,8)`, forensic branch, encoder normalization и forensic fusion.
Обе независимо инициализируются **одним и тем же EMA** завершённого
16-epoch `maxvit-576-fusion-posdice/best.pth` на нашем frozen final fold.
Parent завершил 16 эпох; выбранная EMA epoch12 имеет VAL AIC
0.8489271396621427 и SHA256
`eec0137d859d7ffc301a9fc9c2d079e7811b882df07c4ec59a2ecbaec72db9e3`.
Это parent, обученный из ImageNet, без warm-init, ROI и v5 loss. Старые
stage1-trained checkpoints не используются. B инициализируется parent576,
а A подключается к B отдельно как замороженная coarse-модель для VAL и
инференса. `encoder_weights=none` и `HF_HUB_OFFLINE=1` исключают pretrained
downloads при создании новых моделей.

Каждая модель обучается **6 × 16 000** sampled rows: batch8/workers6,
seed42, свежие AdamW и scheduler, LR3e-5 для всех параметров
(`encoder_lr_scale=1`), EMA0.99, stage2 fraction0.75 и negative fraction0.3.
Аугментации stage1 — base, stage2 — lightfreq. Loss исходный:
pixel BCE по всему batch + positive-only Dice + 0.5 classification BCE;
`v5_core_loss=False`. Никакого дополнительного loss/threshold/size grid в
этот launcher не добавлено.

## Ограниченный перенос геометрии

Новый `--roi-warm-start` вместе с `--init-from P --init-from-ema` включает
отдельный `init_roi_from_576`; прежний generic warm-helper сохраняет запрет
смены разрешения. Переносятся все EMA tensors, включая decoder, classifier
и forensic branch. Изменяются только **22** известные
`net.encoder.model.stages_{s}.blocks.{b}.attn_{block,grid}.attn.rel_pos.relative_position_bias_table`.
Для576 окно18 и TF bias35×35 превращаются в окно14/bias27×27 у A448 либо
окно12/bias23×23 у B384; число heads2/4/8/16 сохраняется.

Используется установленный timm `resize_rel_pos_bias_table` с восстановлением
TF3D shape, как в штатном `checkpoint_filter_fn`. Остальные state keys,
формы, dtype/layout и конечность значений проверяются до единственного
strict load; parent tensors не изменяются. Target разрешён только single
fusion/slim64 normalized A448 либо native-crop B384, epochs6 и
`roi_warm_start=True`. Parent обязан иметь полную adjacent history1..16,
реальный best epoch, EMA и тот же manifest.

`initialization`/`initial.json` фиксируют recipe `maxvit576_ema_to_roi`,
parent epoch/epochs16, `source_state=ema`, source_size576, target_size,
`resized_bias_tables=22`, manifest и SHA256 исходного checkpoint. Изменение
attention geometry и resize входа не сохраняют функцию576: **равенство AIC
zero-step новому и исходному parent не требуется и не заявляется**. Качество
проверяется обычной native VAL в ходе этих шести эпох.
Metadata содержит `validation_semantics=geometry_changed_no_parent_AIC_replay`;
начальная AIC для новой геометрии не выдумывается.

## Crop применяется только при обучении B

Сначала GT приводится к размеру декодированного RGB штатным nearest resize.
Затем из **нативной** пары вырезается одно и то же окно размером
`min(H,384) × min(W,384)`, до квадратного resize и существующих аугментаций.
Для непустой GT с вероятностью0.8 выбирается случайный GT-пиксель; окно
центрируется вокруг него с независимым jitter по каждой оси от −128 до128
и ограничивается границами изображения. В остальных случаях положение
окна выбирается равномерно среди допустимых. Изображения меньше384 не
дополняются: RGB и GT остаются совмещёнными и проходят штатный resize.

После crop и всех аугментаций существующий dataset заново вычисляет label;
при исчезновении GT получает label0 и expert−1. GT-guided crop разрешён
только для train при size384. В VAL этот flag отклоняется; legacy default
`native_crop=False` сохраняет прежний путь обработки и расход RNG.

## Совместный инференс использует только RGB

Фиксированная `DUAL_ROI_POLICY` v2 — `dual_coarse_maxmass_replace`,
coarse448/fine384/window384. A получает весь RGB. Её sigmoid probability
resize-ится к исходным H×W. Окно384 с максимальной суммой этой probability
выбирается через float64 integral image; при равенстве берётся первое
в row-major порядке. B получает RGB этого нативного окна. Её probability
заменяет coarse probability внутри окна; снаружи остаётся результат A.
Для малых изображений окно ограничено исходными размерами.

Получается **ровно два forward**, без третьего router/classifier pass.
Глобальная classification probability берётся только у замороженной A;
classification output B не используется как дополнительный gate. GT,
неотредактированный исходник, source family и prompt на инференсе не нужны.
Нативная probability затем проходит штатные mask/class/area gates; epoch и
пороги выбираются только по совместной native stage2 VAL на прежнем fold.
Многократный выбор на том же holdout сохраняет риск selection optimism.

## Provenance, сохранение и submission

До любого обучения защищены **оба** run directory и все submission paths
обоих запусков: directory, ZIP, validation JSON, ZIP Comet sidecar,
predict/Comet logs. Проверяется фактический SHA256 frozen index:
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
Разбиение и validation rows не меняются, partial runs не принимаются.

До старта A проверяются завершённый16 parent и его best EMA; его SHA256
фиксируется. Перед и после обучения **каждой** модели проверяется
неизменность parent576; после обучения initializer SHA сопоставляется с
metadata нового checkpoint. Обе модели должны ссылаться на один P; подмена initializer,
incomplete history или изменение P останавливают последовательность.

После A проверяются полная история1..6, фактическая лучшая эпоха и EMA.
Её checkpoint SHA фиксируется и проверяется перед B и после B. Primary
checkpoint B содержит собственные model/EMA и self-contained `roi_coarse`:
выбранный EMA A, её args, precision, manifest, source SHA и epoch anchor.
Bundle также сохраняет warm-initialization provenance A. Bundle валидируется;
зависимости от внешних путей P/A для инференса нет.
Best B обязан соответствовать полной истории шести эпох совместной VAL.
`aic.predict` восстанавливает обе модели из одного best B bundle при batch1;
глобальный class gate использует только A. Resume требует совпадающий
`--roi-warm-start` и восстанавливает initialization/встроенную A без внешних
P/A; первоначальные `--init-from` и `--roi-coarse-checkpoint` не передаются.

Порядок фиксирован: **train A → completed-best guard → один best ZIP A →
train B → completed-best/bundle guard → один best ZIP B**. Сбой останавливает
дальнейшие шаги и сохраняет готовые артефакты. Test используется только
существующим `prepare_final_submission.sh` для frozen inference и format
validation после завершения каждого run. Все эксперименты идут в Comet
`aiijc26-slava-stage2-eda-moe`; отдельных posthoc-переподборов здесь нет.

## Проверка вычислений и локальные проверки

Реальный offline CPU-preflight с выбранной parent EMA12, source
`e98ba73acb5d663c9a2c7ec06b67721c2cfc79c6`, выполнен для обеих геометрий:
22 bias tables изменили размер, **606 остальных state tensors совпали
побитно**, оба forward конечны. GPU, данные и скачивания не использовались.
JSON `artifacts/final-metrics/maxvit-roi-warm-preflight.json` сохранён также
как asset базового Comet run. Strict CPU `FlopCounterMode` подтвердил
A448 **52.133554752 GFLOPs**, B384 **37.093523712 GFLOPs**,
суммарно **89.227078464 GFLOPs** при batch1. Учтены оба полных forward,
включая classifier/forensic/fusion. Native resize, integral selection и paste
находятся вне этих model counts.
Это проверка FLOPs; **50 мс на H100 не измерены**.

Synthetic CPU tests проверяют crop/focus/uniform bounds, RGB–GT alignment,
post-augmentation labels, отсутствие crop и новых RNG calls в legacy/VAL,
фиксированные launcher flags/offline mode, защиту всех выходов, завершённость
A/B и parent16, неизменность parent/coarse SHA, совпадение initializer SHA,
embedded provenance и остановку при ошибках. Отдельные adapter tests
сравнивают перенос448/384 со штатным timm filter и проверяют atomic rejection
неподдерживаемых metadata/tensors и сохранение legacy warm-size guard.
Synthetic tests не использовали реальные веса/данные. Указанный отдельно
реальный warm-preflight выполнялся на CPU сервера с уже имеющимся parent;
это проверка переноса и конечности, не результат обучения ROI или его VAL.
