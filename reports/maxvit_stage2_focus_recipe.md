# Подготовленный warm-run: 99% stage2 и deployment-aligned epoch selection

**Не запущен, результатов нет.** `scripts/train_final_maxvit_stage2_focus.sh`
подготовлен как один контролируемый follow-up. Его запуск возможен только
после завершённого ROI, если остаются бюджет и время на все шесть эпох,
артефакты и удаление инстанса. При наблюдаемом темпе warm-run441–444 секунд/эпоха
шесть эпох занимают около 44 минут; с initial VAL/ZIP прежний резерв — 46–48 минут
и $0.34–0.35 при $0.4422/ч. Это уточнение первоначальной оценки 35 минут/$0.26,
не новая аренда и не обещание точной длительности/стоимости. Новые23 thresholds
и cache native geometry меняют VAL workload; полный runtime пока не измерен.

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
