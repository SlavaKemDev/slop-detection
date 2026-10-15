# Завершённый warm-run: 99% stage2 и deployment-aligned epoch selection

**Завершён 6/6**, wrapper закончил работу 15 октября 2026 в 21:17:00 UTC
(16 октября 00:17 МСК). Best=last **epoch 6**, native stage2 AIC
**0.8865790540505394**, Dice 0.796265830345518, FPR 0/432,
mask/class/min-area **0.75 / 0.99 / 0**, keep-small=True. Это результат разрешённой
train-validation; 0.91 не достигнуто, конкурсного test-score пока нет.

`scripts/train_final_maxvit_stage2_focus.sh` запущен после полного ROI.
Epoch durations 411.9–415.8 с, сумма 2485.5 с (**41 мин 25.5 с**, train+VAL),
без initial transfer, финального inference/ZIP и Comet uploads. Прежний
резерв 46–48 мин / $0.34–0.35 был оценкой до запуска; отдельного invoice по этому
run нет. Cache native geometry и sampling/VAL workload менялись одновременно,
поэтому сравнение wall-clock с прежним control не изолирует ускорение cache.

## Завершённая история и отдельная stage1 negative stratum

Главный objective — 1921 stage2 edits + 432 source-clean на 156 сценах.
Полный training `split.json` содержит **3364 VAL rows**, включая stage1;
это прежний manifest 2cda35ff…, не новый fold. Отдельный stage1 FPR рассчитан
на **256 official stage1-negative rows**. Ещё 243 stage1 source-clean и 512
stage1 positives не входят в этот столбец; их нельзя смешивать с 432 stage2 clean.

| Epoch | Stage2 AIC | Stage2 positive Dice | Stage2 FA /432 | Stage1 official FA /256 | GT<1% Dice | Mask / cls |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.875734171 | 0.781771040 | 2/432 | 5/256 | 0.557990 | 0.55 /0.95 |
| 2 | 0.877338837 | 0.793176755 | 8/432 | 7/256 | 0.561487 | 0.50 /0.90 |
| 3 | 0.882087282 | 0.800973088 | 8/432 | 16/256 | 0.577063 | 0.50 /0.80 |
| 4 | 0.880782494 | 0.795783205 | 6/432 | 8/256 | 0.566155 | 0.60 /0.98 |
| 5 | 0.885250401 | 0.794124889 | 0/432 | 8/256 | 0.559208 | 0.70 /0.99 |
| 6, best/last | **0.886579054** | 0.796265830 | 0/432 | 8/256 | 0.561231 | 0.75 /0.99 |

Stage1 official FPR немонотонен: 0.01953125 / 0.02734375 / 0.0625 / 0.03125 / 0.03125 / 0.03125.
У final epoch 6 он **3.125%**, хотя на stage2 source-clean нет наблюдавшихся alarms.
Это существенная разница между разрешёнными validation strata; она не доказывает
причину val/test gap или качество test. Каждая строка использует свои выбранные
stage2 thresholds и изменившиеся weights; рост FPR нельзя причинно приписать
только sampling или только забыванию stage1. Критерий выбора по stage2 не менялся
после наблюдения этой диагностики; альтернативные completed submissions сохранены.

У best epoch 6 stage2 family Dice: PS 0.769177277, FLUX dev 0.786417682,
FLUX fill 0.834353240. GT-area bins: <1% — 0.561231191, 1–5% — 0.855743899,
≥5% — 0.952019426. Эти per-source/size metrics взяты из сохранённого best/history
при shared small-mask gate, без новых порогов или GT/RGB reads.

[Comet полного run](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/b5b0285f3b354d9b9727c69707ac4591).
Один итоговый ZIP сохранён локально в
`artifacts/experiments/maxvit-576-fusion-posdice-warm-stage2-99-smallmask/`:
**2618664 bytes**, SHA256
`93ca2f9eb4145e85924586c3c79c8c01a863c37383dbe2a2f291b0fd73256eb0`.
Все 9 small artifacts source/local SHA/bytes, полная history 1..6 и actual best 6
проверены collector. Все 1890 PNG L, только 0/255, CSV coverage/order и native
sizes подтверждены server proof; локально размеры совпали с verified baseline.
`maxvit_collection_verification.json` хранит проверки. Root отдельно скачал и
проверил **оба checkpoint best/last** 15 октября в 21:23:49 UTC. Каждый имеет
495431886 bytes; оба содержат actual epoch 6, полную history 1..6 и по 628
model/EMA tensors с совпадающими keys и конечными значениями. Проверены parent
EMA 12, frozen fold/recipe, source/local SHA и размер; доказательства —
`checkpoint_source_verification.json` и `checkpoint_verification.json` в run.
Best SHA: `7e544eeebbffeaf2722209c18883fd162b8634f13f1d510274d7d4ce1cbf8973`;
last SHA: `10c887df5d4949842147defdb4118099c4486070d83d6e12c320113e1747e314`.
Small collector веса не читает. Cached VAL NPZ получен в отдельном frozen
robustness audit: original batch1 AIC **0.8863024180479894**, delta к training
batch8 **−0.0002766360**, в пределах заранее заданного допуска 0.002.
Это близкое воспроизведение forward, а не побитное равенство training pass.
Последующий CPU replay AIC/Dice/FPR из этих statistics дал нулевую ошибку.

Initial transfer из прежнего parent EMA 12 воспроизвёл AIC 0.8489271396621427
**с delta 0**, при родительских legacy gates, до любого child training.
Checkpoint SHA из verified submission sidecar:
`7e544eeebbffeaf2722209c18883fd162b8634f13f1d510274d7d4ce1cbf8973`;
training/inference source commit `4d6b6104ddcf8d15898ca34161aad7c7213a2805`.

## Завершённый JPEG audit на разрешённой validation

Frozen inference выполнен на тех же 2353 stage2 VAL rows и 156 сценах:
original RGB, JPEG quality 90 и 75. Перекодирование RGB выполняется в памяти
при исходном размере, до model resize; GT не меняется. Сохранённые mask/class/
min-area gates и keep-small flag не подбирались заново. Это проверка заданного
сдвига входа на train-validation, не доказательство распределения конкурсного
test или причины val/test gap.

| Regime | Focus AIC | Focus gated Dice | Focus FA /432 | Reference AIC | Reference gated Dice | Reference FA /432 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.886302418 | 0.795819648 | 0/432 | 0.871758041 | 0.784100544 | 8/432 |
| JPEG90 | 0.592119548 | 0.421399488 | 2/432 | 0.631744654 | 0.465773100 | 8/432 |
| JPEG75 | 0.466696761 | 0.305683878 | 6/432 | 0.534829801 | 0.369547159 | 14/432 |

Reference — завершённый `maxvit-576-fusion-posdice-small-mask-gate`, его
собственные frozen gates 0.6 / 0.9 / 0, keep-small=True. Original replay delta
reference **+0.0000227284**, тоже проходит допуск 0.002. Сравнение одновременно
включает различия весов и сохранённых gates; это не изолированный ablation.
Focus выигрывает original VAL, но хуже reference в обоих JPEG regimes.
Выбор победителя по исходному stage2 objective после этой диагностики не менялся.

Падение связано с локализацией и с class gate. У focus raw positive Dice до
class gate равен **0.802691240 / 0.519299106 / 0.420133282** для original /
JPEG90 / JPEG75. Gated Dice равен **0.795819648 / 0.421399488 / 0.305683878**.
Таким образом, даже снятие class gate не восстановило бы исходное качество
локализации. У reference raw Dice — 0.792098373 / 0.541707396 / 0.467015837;
focus хуже reference на JPEG уже до class gate.

| Focus diagnostic | Original | JPEG90 | JPEG75 |
|---|---:|---:|---:|
| Positive cls_prob < 0.99, /1921 | 339 (17.65%) | 1135 (59.08%) | 1388 (72.25%) |
| Positive masks реально обнулены gate, /1921 | 42 (2.19%) | 300 (15.62%) | 346 (18.01%) |
| Median positive cls_prob | 0.999965 | 0.909907 | 0.373876 |
| Median clean cls_prob | 0.026563 | 0.026786 | 0.019719 |

Эти два counts различаются, поскольку candidate masks строго меньше 1%
сохраняются независимо от class gate. Все quantiles 0/5/25/50/75/95/100%
сохранены в `gate_vs_segmentation_diagnostic.json`, без нового подбора gates.
Сами audits отмечены `thresholds_tuned=False`, `test_accessed=False`.

[Comet focus audit](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/b66eea3416654d15aed979dfda7286cb),
[Comet reference audit](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/055ea0d4d9464f56bae40a51059cbb2a).
Оба завершены, queue exit 0 в 21:34:57 UTC. В
`artifacts/final-metrics/<run>-robustness/` сохранены по шесть JSON/NPZ с
проверенными source/local SHA и bytes. Порядок всех labels, img_path, source и
group точно совпал с index SHA 2cda35ff…; statistics конечны. В каждом
`cpu_metric_replay.json` все три AIC/Dice/FPR и gated arrays воспроизведены
точно с shared production gates. Ни веса, ни RGB/GT pixels для CPU replay
не читались. Дополнительные ZIP для этих stress regimes не создавались.

## Зафиксированный протокол

Гипотеза: после обучения на обоих этапах уменьшение доли stage1 при позднем
дообучении может помочь локализации stage2. Её мотивирует последовательность
stage1-pretrain → stage2-finetune из peer-рецептов; их веса и результаты в
этот эксперимент не переносятся. Здесь **99% stage2, 1% stage1**, не pure
stage2: это ожидаемые sampling-массы, не фиксированная пропорция в каждом
batch. Существующий sampler требует fraction строго между 0 и 1, его код
не меняется. Уменьшение stage1 может также ухудшить перенос или FPR.

Run `maxvit-576-fusion-posdice-warm-stage2-99-smallmask` сравнивается с обычным
`maxvit-576-fusion-posdice-warm-control`. Отличаются **две части протокола**:
`--stage2-fraction 0.75 → 0.99` и выбор thresholds/лучшей эпохи сразу по
`--keep-small-masks`. Это не изолированный sampling ablation. Численные
параметры training и архитектура в остальном совпадают:
single MaxViT576, normalized encoder, raw-RGB forensic fusion, slim UNet
`(64,32,16,8,8)`, positive-only Dice и исходный BCE/classification loss,
6×16 000 draws, batch8/workers6, seed42, LR3e-5 всех параметров
(`encoder_lr_scale=1`), EMA0.99, negative fraction0.3, stage1 base/stage2
lightfreq, NHWC и native VAL. V5-core, MoE и native-crop выключены.

Инициализация — та же выбранная EMA epoch12 завершённого base16,
`maxvit-576-fusion-posdice/best.pth`, SHA256
`eec0137d859d7ffc301a9fc9c2d079e7811b882df07c4ec59a2ecbaec72db9e3`.
Новый optimizer/scheduler; не продолжается состояние контрольного child.
Frozen index SHA256:
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
Выбор по stage2 VAL, fold и обе validation-страты остаются прежними.
Initial native VAL штатно проверяет перенос при сохранённых **parent gates
и parent keep-small flag**, по умолчанию False у прежнего baseline. Флаг
нового child не применяется к zero-step проверке. Веса родителя сохраняются.

## Выбор эпохи в той же политике, что и deployment

Прежние raw runs выбирали best epoch с legacy class gate, а после полного
обучения отдельно калибровались с keep-small=True. Лучшая legacy эпоха может
не быть лучшей для фактически сдаваемой политики. Новый opt-in
`aic.train --keep-small-masks` выбирает каждую эпоху сразу на тех же2353
stage2 native VAL rows с полной сеткой **23 mask ×13 class × min-area0**.
Mask thresholds0.05…0.95 шаг0.05 плюс0.975/0.99/0.995/0.999; class thresholds
0/.1/.2/.3/.4/.5/.6/.7/.8/.9/.95/.98/.99. Candidate masks строго меньше1%
сохраняются независимо от class gate; ровно1% остаётся class-gated.

Shared `suppressed_by_gates` применяется также к per-source и GT-size Dice;
stage1 FPR остаётся отдельным diagnostic, а основной AIC выбирается только
по stage2. Flag сохраняется в config/checkpoint args, поэтому существующие
predict/benchmark воспроизводят выбранные gates без нового posthoc tuning.
DefaultFalse оставляет прежнюю19-threshold/min-area сетку и legacy objective.
Resume обязан явно сохранить тот же bool; менять criterion посреди history
запрещено. Новый opt-in требует полного prepared/native fold без limits,
native-crop и ROI-warm; существующее ROI обучение продолжает старый objective.

Launcher до обучения защищает run directory и шесть submission paths,
проверяет полную parent history1..16, best/EMA/архитектуру, index и точный
parent SHA. Создание модели использует `encoder_weights=none` и
`HF_HUB_OFFLINE=1`, без скачивания данных/весов. После шести эпох проверяются
неизменность parent, initializer SHA, `source_state=ema`, конечные AIC и
history1..6, keep-small=True в config/best/last и соответствие best реальному
maximum history. Затем существующий wrapper создаёт **один ZIP по best VAL
checkpoint**, уже содержащему deployment policy. Дополнительной posthoc
калибровки и ZIP на каждой эпохе нет.
Сбой guard/обучения не запускает подготовку submission. Comet project —
`aiijc26-slava-stage2-eda-moe`, имя совпадает с run. Пороги и лучший checkpoint
выбираются только на прежней разрешённой VAL; test используется лишь для
frozen inference и форматной проверки. Выбор по тому же holdout сохраняет
selection optimism, независимый прирост заранее не заявляется.

## Устранение повторного RGB-декодирования в native VAL

VAL sample теперь сохраняет исходные `native_hw` до crop/resize/аугментаций.
Обычный native evaluator использует эти размеры вместо повторного чтения
полного RGB только ради `shape`; raw mask, nearest alignment, probability
resize и все вычисления Dice/area остаются прежними. Legacy datasets без
metadata сохраняют прежний путь. ROI callback по-прежнему загружает полный RGB,
так как ему нужны пиксели. TRAIN не получает нового ключа, RNG/labels/sampling
не меняются; исходный ROI-процесс продолжает загруженный ранее код.

На серверном CPU smoke12 stage2 VAL RGB повторный decode занял в сумме
139.0мс, медиана11.0мс. Полный epoch speedup этим не измерен; выборка мала.
31 affected CPU tests прошёл, включая побитно одинаковые cached/legacy
ValStats, исходные размеры8×8 до resize2×2, неизменные TRAIN keys и фактический
RGB reload для ROI. Независимое review чистое. Это оптимизация ввода,
не новый training/validation split и не изменение objective.
