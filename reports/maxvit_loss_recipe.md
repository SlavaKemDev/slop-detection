# Контролируемая warm-пара: текущий loss и v5 core loss

Подготовлен один loss-only эксперимент от **одного и того же завершённого
16-epoch `maxvit-576-fusion-posdice/best.pth` EMA**. Реальных результатов пары
на момент подготовки нет. Старые stage1-trained веса не используются;
переносится фиксированная идея loss из исторического рецепта.

Оба запуска: MaxViT-T, native-validation, input576, slim UNet
`(64,32,16,8,8)`, encoder normalization и отдельная forensic fusion,
`positive_only_dice=True`, один segmentation head. Свежий AdamW и scheduler
на **6 × 16 000** sampled rows в каждом запуске, batch8/workers6, seed42,
LR **3e-5** всех параметров (`encoder_lr_scale=1`), EMA0.99,
stage2 fraction0.75 / negative fraction0.3, base-аугментации stage1 и
lightfreq stage2. По сравнению с parent это одинаковый для обоих новых run
warm-режим; причинное сравнение делается между двумя children.

`bash scripts/train_final_maxvit_loss_pair.sh` последовательно запускает:

- `maxvit-576-fusion-posdice-warm-control` — текущий positive-only Dice loss;
- `maxvit-576-fusion-posdice-warm-v5-core` — тот же CLI плюс `--v5-core-loss`.

Comet project — `aiijc26-slava-stage2-eda-moe`. Различаются только loss flag,
имена run и output. Веса encoder не скачиваются: модель создаётся с
`encoder_weights=none`, затем штатный `--init-from-ema` переносит parent EMA
и проверяет zero-step native stage2 validation на сохранённых parent gates.

## Что именно сравнивается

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

До старта любого child launcher проверяет отсутствие **обоих** output и всех
submission paths обоих run: directory, ZIP, validation JSON, ZIP Comet sidecar,
predict/Comet logs в `FINAL_SUBMISSION_DIR` (default `/workspace/submissions`),
завершённую историю parent1..16 и соответствие его best checkpoint лучшей
эпохе, EMA, архитектуру/нормализацию/fusion/ширины и отсутствие ROI/posthoc/
v5-core parent. Parent и фактический index должны иметь frozen manifest SHA
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
`validate_parent` также исключает truncated/non-native/non-prepared runs.

SHA256 parent фиксируется один раз и проверяется перед и после каждого
child; trainer `initial.json` обязан подтвердить этот SHA и `source_state=ema`,
а child history — все эпохи1..6. Сбой control или изменение parent прерывает
пару до variant. Существующие результаты сохраняются, автоматического
resume/перезапуска этой парой нет.

После completed-child guard вызывается существующий
`prepare_final_submission.sh` на сохранённом best checkpoint до старта
следующего child: **train control → prepare control → train variant → prepare
variant**. Он делает frozen test inference, format/native-size validation и
логирование ZIP в тот же Comet run. Tail-калибровка в эту пару не добавлена.
Ошибка обучения, provenance guard или подготовки submission останавливает
дальнейшие шаги и сохраняет уже созданные артефакты.

Split, sampler, архитектура и inference policy общие. Выбор checkpoint и
глобальных порогов остаётся на прежней stage2 validation; повторный выбор на
том же holdout сохраняет риск selection optimism. Test не используется для
обоснования loss или параметров. Для каждого завершённого run создаётся один
ZIP по его best VAL checkpoint. Проверка аппаратного времени в эту пару
не добавлена.
