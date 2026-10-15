# Matched warm follow-ups: v5 core loss, контроль и family MoE2

Подготовлены три запуска от **одного и того же завершённого
16-epoch `maxvit-576-fusion-posdice/best.pth` EMA**. Все три уже завершили6/6;
raw best AIC v5-core0.8543721599, control0.8564160487, MoE0.8519618780.
После frozen small-mask калибровки —0.8773247191/0.8690554839/0.8779924550;
[полные результаты и provenance](final_experiments.md). Это один fold/seed,
победы loss над контролем статистически не установлено. Один single-head контроль используется
для двух сравнений: loss и family MoE2, без повторного обучения второго
одинакового контроля. Старые stage1-trained веса не используются;
переносится фиксированная идея loss из исторического рецепта.

Все три запуска: MaxViT-T, native-validation, input576, slim UNet
`(64,32,16,8,8)`, encoder normalization и отдельная forensic fusion,
`positive_only_dice=True`. Свежий AdamW и scheduler
на **6 × 16 000** sampled rows в каждом запуске, batch8/workers6, seed42,
LR **3e-5** всех параметров (`encoder_lr_scale=1`), EMA0.99,
stage2 fraction0.75 / negative fraction0.3, base-аугментации stage1 и
lightfreq stage2. По сравнению с parent это одинаковый для трёх новых run
warm-режим; сравниваются соответствующие children с одним общим контролем.

`bash scripts/train_final_maxvit_followups.sh` последовательно запускает:

- `maxvit-576-fusion-posdice-warm-v5-core` — тот же single-head CLI плюс `--v5-core-loss`;
- `maxvit-576-fusion-posdice-warm-control` — текущий positive-only Dice loss;
- `maxvit-576-fusion-posdice-warm-moe` — исходный BCE + positive-only Dice без v5 bundle,
  `num_experts=2` вместо 1, RGB family router и его существующий CE weight0.2.

V5-core выполняется первым по приоритету качества. Это только порядок
независимых запусков: все три инициализируются тем же parent EMA и seed42.

Comet project — `aiijc26-slava-stage2-eda-moe`. В loss-паре различаются только
loss flag, имена run и output. MoE отличается от контроля архитектурой двух
экспертов и router CE; его `v5_core_loss=False`, поэтому изменения loss и MoE
не смешиваются. Остальные training flags общие. Веса encoder не скачиваются: модель создаётся с
`encoder_weights=none`, затем штатный `--init-from-ema` переносит parent EMA
и проверяет zero-step native stage2 validation на сохранённых parent gates.

## Loss-пара: что именно сравнивается

Для каждого изображения `p = sigmoid(mask_logits)`, `y` — GT после train
аугментаций. `P = {sum(y)>0}`, `N = {label<0.5}`. `BCE_P` — среднее
pixel BCE сначала внутри изображения, затем по P; `Dice_P` — soft Dice
loss по P. Для Lovasz используются только изображения с непустой бинарной
GT `y>0.5`: SMP `LovaszLoss(binary, per_image=True, from_logits=True)`.

```text
control = BCE_all_pixels + Dice_P + 0.5 * BCE_cls_all
v5_core = BCE_P + Dice_P + 0.5 * Lovasz_hardGTpositive
        + 0.1 * mean_N(relu(mean_pixels(p) - 0.005))
        + 0.5 * BCE_cls_all
```

Пустые подмножества дают нулевое слагаемое с сохранённым графом.
Variant убирает dense pixel BCE на negatives, сохраняя supervision через
classification и negative-area penalty. Positive Dice общий с control;
Lovasz добавляет региональный surrogate, а площадь negatives штрафуется
после фиксированного 0.5% порога. Этот порог и коэффициенты перенесены из
заранее выбранной идеи loss; они здесь не подбираются на test/validation.
Focal выключен, BCE/Dice/classification coefficients — 1/1/0.5.

Это проверка **фиксированного bundle из трёх изменений loss**, без разложения
его составляющих по отдельности. Она не воспроизводит весь исторический v5:
старые веса, старый split, полный набор прежних loss/augment/deployment
настроек и старые оценки качества сюда не переносятся. Результат заранее
не гарантирован: исчезновение negative pixel BCE может ухудшить FPR.

## Guard и неизменность validation

До старта любого child launcher проверяет отсутствие **всех трёх** output и всех
submission paths трёх run: directory, ZIP, validation JSON, ZIP Comet sidecar,
predict/Comet logs в `FINAL_SUBMISSION_DIR` (default `/workspace/submissions`),
завершённую историю parent1..16 и соответствие его best checkpoint лучшей
эпохе, EMA, архитектуру/нормализацию/fusion/ширины и отсутствие ROI/posthoc/
v5-core parent. Parent и фактический index должны иметь frozen manifest SHA
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
`validate_parent` также исключает truncated/non-native/non-prepared runs.

SHA256 parent фиксируется один раз и проверяется перед и после каждого
child; trainer `initial.json` обязан подтвердить этот SHA и `source_state=ema`,
а child history — все эпохи1..6. Сбой любого шага или изменение parent
прерывает оставшиеся follow-ups. Существующие результаты сохраняются,
автоматического resume/перезапуска этим launcher нет.

После completed-child guard вызывается существующий
`prepare_final_submission.sh` на сохранённом best checkpoint до старта
следующего child: **train variant → prepare variant → train control → prepare
control → train MoE → prepare MoE**. Он делает frozen test inference,
format/native-size validation и логирование ZIP в тот же Comet run.
Tail-калибровка в эти follow-ups не добавлена.
Ошибка обучения, provenance guard или подготовки submission останавливает
дальнейшие шаги и сохраняет уже созданные артефакты.

Split и sampler общие; архитектура и inference policy одинаковы внутри
single-head loss-пары. MoE на validation/inference выбирает эксперта только
из RGB через router; GT/source не требуются как inference input.
Выбор checkpoint и
глобальных порогов остаётся на прежней stage2 validation; повторный выбор на
том же holdout сохраняет риск selection optimism. Test не используется для
обоснования loss или параметров. Для каждого завершённого run создаётся один
ZIP по его best VAL checkpoint. Проверка аппаратного времени в этот launcher
не добавлена.
