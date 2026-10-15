# Обучаемый native ROI: фиксированные A448 + B384

Подготовлен один двухмодельный рецепт; результатов обучения на момент этой
записи нет. Цель — дать fine-модели нативные пиксели небольшой области,
сохранив контекст coarse-модели и лимит вычислений. Размеры, sampling и
обучение фиксируются до оценки VAL. Прежний posthoc B4 ROI с одним и тем же
backbone в двух проходах не переносится в этот рецепт.

`bash scripts/train_final_native_roi.sh` запускает последовательно:

- `maxvit-448-roi-coarse` — A: полный RGB, input448, обычная native VAL;
- `maxvit-384-roi-native-fine` — B: native crop до resize/аугментаций,
  input384, совместная native VAL с замороженным лучшим EMA модели A.

Обе модели — single-head `tu-maxvit_tiny_tf_512.in1k`, UNet
`(64,32,16,8,8)`, forensic branch, encoder normalization и forensic fusion.
Они независимо начинают с уже кешированных ImageNet weights. Старые
stage1-trained checkpoints, warm-start и перенос positional weights из A
в B не используются. `HF_HUB_OFFLINE=1` запрещает launcher скачивать веса;
перед реальным запуском требуется проверить наличие нужного кеша.

Каждая модель обучается **6 × 16 000** sampled rows: batch8/workers6,
seed42, AdamW LR2e-4 для decoder/classifier/forensic и 4e-5 для encoder
(`encoder_lr_scale=0.2`), EMA0.99, stage2 fraction0.75 и negative fraction0.3.
Аугментации stage1 — base, stage2 — lightfreq. Loss исходный:
pixel BCE по всему batch + positive-only Dice + 0.5 classification BCE;
`v5_core_loss=False`. Никакого дополнительного loss/threshold/size grid в
этот launcher не добавлено.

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

После A проверяются полная история1..6, фактическая лучшая эпоха и EMA.
Её checkpoint SHA фиксируется и проверяется перед B и после B. Primary
checkpoint B содержит собственные model/EMA и self-contained `roi_coarse`:
выбранный EMA A, её args, precision, manifest, source SHA и epoch anchor.
Bundle валидируется; зависимость от внешнего пути A для инференса отсутствует.
Best B обязан соответствовать полной истории шести эпох совместной VAL.

Порядок фиксирован: **train A → completed-best guard → один best ZIP A →
train B → completed-best/bundle guard → один best ZIP B**. Сбой останавливает
дальнейшие шаги и сохраняет готовые артефакты. Test используется только
существующим `prepare_final_submission.sh` для frozen inference и format
validation после завершения каждого run. Все эксперименты идут в Comet
`aiijc26-slava-stage2-eda-moe`; отдельных posthoc-переподборов здесь нет.

## Проверка вычислений и локальные проверки

Независимый strict CPU `FlopCounterMode` профиль свежих моделей без pretrained
downloads дал A448 **52.133554752 GFLOPs**, B384 **37.093523712 GFLOPs**,
суммарно **89.227078464 GFLOPs** при batch1. Учтены оба полных forward,
включая classifier/forensic/fusion. Native resize, integral selection и paste
находятся вне этих model counts. Профиль сохранён в ignored
`artifacts/final-metrics/maxvit-trained-roi448-384-flops.json`
(model source SHA256 `85f7bb36fdd5ebe97bef11788b7a03e9f88f64a08afe078867e9598c60bfac2f`).
Это проверка FLOPs; **50 мс на H100 не измерены**.

Synthetic CPU tests проверяют crop/focus/uniform bounds, RGB–GT alignment,
post-augmentation labels, отсутствие crop и новых RNG calls в legacy/VAL,
фиксированные launcher flags/offline mode, защиту всех выходов, завершённость
A/B, неизменность coarse SHA, embedded provenance и остановку при ошибках.
Настоящее обучение, тестовые RGB и реальные checkpoint weights локально
для этих проверок не загружались.
