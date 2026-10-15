# Обучаемый native ROI: warm EMA576 → фиксированные A448 + B384

Подготовлен один двухмодельный рецепт; **обучение ROI ещё не запускалось**.
Он следует только после успешного завершения всех трёх warm follow-ups
v5-core → single-control → MoE. Цель — дать fine-модели нативные пиксели небольшой области,
сохранив контекст coarse-модели и лимит вычислений. Размеры, sampling и
обучение фиксируются до оценки VAL. Прежний posthoc B4 ROI с одним и тем же
backbone в двух проходах не переносится в этот рецепт.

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
