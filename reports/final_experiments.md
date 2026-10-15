# Финальные эксперименты: slava-stage2-eda-moe

## Итог обучения и сохранения артефактов 16 октября 2026, 00:40 МСК

Выбран **`maxvit-576-fusion-posdice-warm-stage2-99-smallmask`**, EMA epoch 6:
native stage2 VAL AIC **0.8865790540505394**, Dice **0.796265830345518**,
FPR **0/432**. Обучение завершено 6/6; best и last относятся к шестой эпохе.
До целевых 0.91 не дошли. Нового результата в конкурсной системе пока нет.

Один и тот же manifest
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`
сохраняет группы train/VAL. Основной objective: 2353 stage2 VAL rows,
1921 edits и 432 source-clean на 156 сценах. Полный manifest содержит
3364 VAL rows с дополнительными stage1-стратами; они не входят в основной AIC.
Максимум среди четырёх завершённых политик зафиксирован до JPEG-аудита:

| Политика | AIC на исходном stage2 VAL |
|---|---:|
| MoE, RGB routing и отдельные пороги экспертов | 0.878208651955 |
| Обученный native ROI, best1 | 0.878397219630 |
| **Stage2 99%, deployment-aligned selection, best6** | **0.886579054051** |
| Обученный native ROI, completed last6 + calibration | 0.874372358937 |

У лидера один normalized MaxViT-T encoder @576, slim UNet `(64,32,16,8,8)`,
forensic RGB fusion и image classifier. Сохранены BF16/channels-last,
mask/class/min-area **0.75/0.99/0**, `keep_small_masks=True`.
Модельный forward — **93.005325888 GFLOPs**; H100 latency по просьбе пользователя
не измерялась. На инференсе достаточно одного RGB-изображения.
[Полная история и протокол](maxvit_stage2_focus_recipe.md),
[Comet](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/b5b0285f3b354d9b9727c69707ac4591).

ZIP лидера уже на Mac, **2618664 bytes**, все 1890 масок и CSV проверены:
`artifacts/experiments/maxvit-576-fusion-posdice-warm-stage2-99-smallmask/`.
SHA256: `93ca2f9eb4145e85924586c3c79c8c01a863c37383dbe2a2f291b0fd73256eb0`.
Best/last скачаны и прошли source/local SHA, проверку полной истории, инициализации,
рецепта и конечности 628 model + 628 EMA tensors. Оба файла по **495431886 bytes**:

| Файл | SHA256 |
|---|---|
| `checkpoints/best.pth` | `7e544eeebbffeaf2722209c18883fd162b8634f13f1d510274d7d4ce1cbf8973` |
| `checkpoints/last.pth` | `10c887df5d4949842147defdb4118099c4486070d83d6e12c320113e1747e314` |

FPR 0 относится к наблюдавшимся source-clean VAL строкам, а не к новым доменам.
На отдельной official stage1-negative страте у best6 — 8/256 ложных тревог.
Tiny Dice равен 0.561231; локализация малых изменений остаётся слабым местом.
Повторный выбор моделей и порогов по одному holdout сохраняет selection optimism.
Устранение val/test-разрыва этими числами не доказано.

### Проверка JPEG-устойчивости с фиксированными порогами

Оба аудита завершены в Comet. Source/local SHA и CPU replay всех трёх режимов
совпали точно: AIC/Dice/FPR и gated arrays, 2353 строки и 156 сцен в прежнем порядке.
GT, веса и пороги не менялись; test не использовался.

| Native RGB regime | Focus best6 AIC | Base16 small-mask AIC |
|---|---:|---:|
| Исходный | 0.886302 | 0.871758 |
| JPEG quality 90 | 0.592120 | 0.631745 |
| JPEG quality 75 | 0.466697 | 0.534830 |

Focus лучше на исходной VAL, но хуже reference на обоих JPEG-режимах.
Его raw Dice до class gate падает 0.802691 → 0.519299/0.420133;
с gate — 0.795820 → 0.421399/0.305684. Это не только ошибка калибровки
classifier: снятие gate не восстанавливает исходную сегментацию.
Следующий осмысленный training-контроль — JPEG до resize; он не запускался.
Эти результаты не доказывают JPEG-сдвиг конкурсного test и не служат его оценкой.
[Подробная EDA-находка](../EDA_FINDINGS_STAGE2.md).

### Воспроизводимый релиз и завершение аренды

`artifacts/releases/final-selected/source.zip` собран из точных Git objects
коммита `01130f614414b23755f763bcf2febc334bb1faf4`; его `aic/` побитно совпадает
с training source `4d6b610`. В архиве 19 файлов по явному whitelist, без данных,
весов, `.env`, ключей и интерфейса. SHA256 исходников:
`eb66a5eab8fea3e2d19f66d4289c11f265e8ce9921b210f0a954a5d2fa9e5088`.

Архив передан на сервер и распакован в новую папку. Инференс выполнен из неё
с сохранённым best EMA6, выбранными gates, batch1 и тем же runtime, без обучения
или повторного создания ZIP. **CSV совпал побайтно, все 1890 декодированных PNG
совпали точно**, включая размер, L-mode и значения 0/255. Proof сохранён на Mac:
`artifacts/releases/final-selected/reproduction_verification.json`, SHA256
`ef303ed7ebcefe449f85a8fa5cf96060365ce2ae9b8a9a1e9671a7aecb2beabf`.
`manifest.json` обновлён на verified status. README внутри неизменённого ZIP
описывает момент сборки до replay; актуальное подтверждение хранится рядом.
Это проверка воспроизведения в записанном runtime, не H100 latency benchmark
и не гарантия побитного совпадения на другом backend.

После сохранения всех нужных артефактов Vast **56007062 удалён** через MCP
16 октября в **00:39:47 МСК**; в 00:39:58 `list_instances` вернул пустой список.
Proof: `artifacts/final-metrics/vast-final-cleanup.json`. Платных инстансов
по этому ключу не осталось. Консервативная оценка расходов на момент удаления —
**$19.8831, включая $1 резерва**, proxy-сценарий — $16.7633; это расчётные сценарии,
не проверенный invoice. Лимит $20 не увеличивался. Реестр содержит 27 сохранённых
сабмитов; losing last6-cal веса повторно на Mac не скачивались.

## Архив: состояние 15 октября, 15:57 UTC

Статус на 15 октября 2026, 15:57 UTC: текущий выбор по прежней stage2
VAL — **`maxvit-576-fusion-posdice-warm-moe-small-mask-gate`**:
AIC **0.8779924549775528**, Dice **0.782519207533482**, FPR **0**,
mask/class/min-area **0.5/0.99/0**, `keep_small_masks=True`.
[Comet выбранной политики](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/a55a0ace72854bc1bd25ef5e08b76c12).

Это frozen-инференс EMA6 завершённого 6/6 MoE, а не новая обученная эпоха:
`epoch=6` — anchor родителя. В экспортированном `best.pth` веса EMA находятся
в `model`, `ema=None`, optimizer отсутствует. Выбор использует только VAL.
Class gate сохраняет candidate mask строго меньше 1% изображения; min-area
остаётся общим. RGB-router выбирает одну из двух decoder-голов без GT.
Strict профиль выбранной головы с общими encoder/router/forensic:
**93.005327936 GFLOPs**; H100 latency по просьбе пользователя не измерялась.

На Mac проверены frozen checkpoint и best/last обученного родителя:
source/local SHA и bytes, CPU mmap metadata и атомарное сохранение без partial.
Все **692 tensors** frozen `model` точно равны `ema` родительского best
(`torch.equal` для каждого tensor).
Веса находятся в `artifacts/experiments/<run>/checkpoints/`:

| Run / файл | Bytes | SHA256 |
|---|---:|---|
| `maxvit-576-fusion-posdice-warm-moe/best.pth` | 504610102 | `88acdb07116cedd83ba80b3243bc0fdd48a2ee97e77deb8c242e884cb93bf729` |
| `maxvit-576-fusion-posdice-warm-moe/last.pth` | 504610102 | `ef80e208a4be87d42b6271148104c19fa32b26a7f6d76991b7e77b784e3d9698` |
| `maxvit-576-fusion-posdice-warm-moe-small-mask-gate/best.pth` | 126278498 | `7bf6f133852e5ffaca41262d7760dceb0a6c5d8bc5488417b7e663057f1cdf60` |

Отдельного policy-last нет: last6 сохранён у обученного родителя. Proof:
`checkpoint_verification.json` в обеих папках и
`frozen_parent_state_verification.json` у выбранной политики.
Её ZIP **2 998 699 bytes**, SHA256
`01628148493feaab9b089937feb6f33b5c7cc02b6c988a0fda990ee2f87a5d57`,
сохранён в `artifacts/experiments/maxvit-576-fusion-posdice-warm-moe-small-mask-gate/`.

## Четыре завершённые frozen small-mask политики

Один заранее фиксированный native VAL grid: 23 mask thresholds ×13 class
thresholds, min-area0. Обучение не повторялось; экспорт сохраняет EMA каждого
завершённого родителя. Во всех четырёх проходах исходная политика воспроизвелась
с **replay delta AIC=0**. В таблице `AIC / Dice / FPR`; gates — mask/class/min-area.

| Родитель | Старые AIC / Dice / FPR | Старые gates | Новые AIC / Dice / FPR | Новые gates |
|---|---|---|---|---|
| [Base16](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/cabb0b1f152c48c79c3b924c0cba5222) | 0.8489271397 / 0.767898 / 0.050926 | 0.95/0/0 | 0.8717353124 / 0.784064 / 0.018519 | 0.6/0.9/0 |
| [Warm v5-core6](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/c2a4c664b475466d852ee03406f2299e) | 0.8543721599 / 0.759184 / 0.023148 | 0.65/0.6/0 | 0.8773247191 / 0.784310 / 0.004630 | 0.55/0.99/0 |
| [Warm control6](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/cd32ca871da74e1d929eb99e60738a11) | 0.8564160487 / 0.777140 / 0.046296 | 0.9/0/0 | 0.8690554839 / 0.779739 / 0.018519 | 0.5/0.99/0 |
| [Warm MoE6](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/a55a0ace72854bc1bd25ef5e08b76c12) | 0.8519618780 / 0.785610 / 0.069444 | 0.9/0/0 | **0.8779924550 / 0.782519 / 0** | 0.5/0.99/0 |

Для каждой политики сохранены `summary.json`, `best.json`, `validation_stats.npz`,
Comet/split, один ZIP и его sidecars в `artifacts/experiments/<parent>-small-mask-gate/`.
Source/local SHA/size и CSV coverage/order, все 1890 PNG L, только 0/255, и native sizes
проверены. Каждый NPZ содержит 2353×23 конечных значений; пути, группы и labels
точно совпадают с fixed manifest. Независимый NumPy replay проверил старую,
новую при старых gates, выбранную и каждую threshold-политику;
`validation_npz_verification.json` хранит proof без test learning.

Прирост MoE над v5-core после калибровки — лишь **0.000667736 AIC**;
парный scene-bootstrap 95% CI **[−0.005609, +0.006914]** включает ноль.
[Диагностика калибровки](validation_calibration_diagnostics.md) также показывает
ограничения threshold crossfit. FPR0 относится к 432 clean VAL rows этих
156 сцен и не доказывает нулевой FPR на новых данных. Общий holdout, подбор
checkpoint/thresholds и surrogate negatives
сохраняют неопределённость; систематический разрыв с внешним score не устранён
этими числами. [Мотивация правила малых масок](small_mask_class_gate.md).

## Завершённый single-head control: 6/6

`maxvit-576-fusion-posdice-warm-control`: лучшая EMA epoch5,
AIC **0.8564160487103016**, Dice **0.7771397460192603**,
FPR **0.046296296296296294**, mask/class/min-area **0.9/0/0**.
Last6 AIC **0.8533486575541045**.
[Comet control](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/ae236f03b67a46f5a96e656591bf705a).

На Mac сохранены и проверены ZIP/метаданные и оба checkpoint в
`artifacts/experiments/maxvit-576-fusion-posdice-warm-control/`:

| Файл | Bytes | SHA256 |
|---|---:|---|
| `checkpoints/best.pth` | 495431182 | `4a44884d3d9d0c62bf5259ba165c6132de00d43ff4f7012993642051f978e8e7` |
| `checkpoints/last.pth` | 495431822 | `0108b22e38de936b09f0c090a3d262a68585b54cc54379c0d66d51b4093cb234` |
| `maxvit-576-fusion-posdice-warm-control.zip` | 3738250 | `0548d19bb38dd35465d21448eb42ed380ef4877138366698a482926884195071` |

Контроль независимо начал с той же base EMA12/eec0137… и initial delta0,
6×16 000, LR3e-5 всех параметров, seed42, EMA0.99. Это исходный BCE +
positive-only Dice, `v5_core_loss=False`; архитектура и инференс прежние.
Один seed не доказывает причинный эффект отдельных компонентов loss.

## Завершённый v5-core: 6/6

Предыдущий рекорд `maxvit-576-fusion-posdice-warm-v5-core`: лучшая EMA5,
AIC **0.8543721598536124**, Dice **0.7591840980026275**,
FPR **0.023148148148148147**, gates **0.65/0.6/0**;
last6 AIC **0.8524032309684301**.
[Comet v5-core](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/ed988a492e0a47b6a17a848a0e89d4db).
На Mac сохранены и проверены ZIP/метаданные и оба checkpoint в
`artifacts/experiments/maxvit-576-fusion-posdice-warm-v5-core/`.
ZIP 3731539 bytes SHA256
`b31454e9b1e815bbc3f61c6fd11145c0aa4421701c4a29d5c5263cb9cd2eb733`;
best5 495431374 bytes SHA256
`307e95835ea91fb4c955f1678bad5082a6d9f6b36625ccda43c128724a039784`;
last6 495432014 bytes SHA256
`e858d86da9661fd0d52596d5e8e8c41ab5009509cde8afa4d9039ab9f316bd72`.
`v5_core_loss` меняет только train criterion, не архитектуру/инференс.

## Завершённый parent base16 и его threshold-tail

**Raw `maxvit-576-fusion-posdice`**: все 16 эпох завершены, лучшая EMA epoch12,
AIC **0.8489271396621427**, Dice **0.7678980238813498**, FPR
**0.05092592592592592**, mask/class/min-area **0.95/0/0**. Последняя epoch16:
AIC **0.847298246073623**. Это train-validation, score платформы неизвестен.
[Comet base16](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/cda2c064e37044c0881ad4111fe1fce0).

Модель — normalized MaxViT-T@576, slim UNet `(64,32,16,8,8)`, отдельная
forensic fusion от raw RGB0..1, positive-only Dice, stage2 lightfreq,
NHWC/BF16. Base обучен из ImageNet, без stage1-trained ancestor:
16×16 000 sampled rows, batch8/workers6, LR2e-4, EMA0.99.
Strict single-forward профиль — **93.005325888 GFLOPs**, 30 887 835 параметров.
H100 latency по просьбе пользователя не измерялась; FLOPs не подтверждают 50 ms.

В `artifacts/experiments/maxvit-576-fusion-posdice/` сохранены JSON, raw ZIP
и оба полных checkpoint в подкаталоге `checkpoints/`. Source size/SHA,
metadata best12/history1..16 и формат submission проверены:

| Файл | Bytes | SHA256 |
|---|---:|---|
| `checkpoints/best.pth` | 495435214 | `eec0137d859d7ffc301a9fc9c2d079e7811b882df07c4ec59a2ecbaec72db9e3` |
| `checkpoints/last.pth` | 495437646 | `1382151e30f742e0d3b338a5c39f40b4cc02a14b4db364a9c18c110cfa688370` |
| `maxvit-576-fusion-posdice.zip` | 3079008 | `275f2bcc04e94020686a672e2aa002c6872e67be60fc7218d748d8ef61c74db1` |

После завершения 16 эпох выполнен фиксированный VAL threshold-tail. Replay delta
и прирост AIC — **0**; остаются 0.95/0/0 и та же AIC 0.8489271396621427.
При равенстве выбран raw с более простым provenance, независимо от test.
Это выбор между двумя политиками завершённого base, не текущий глобальный лидер.
[Comet tail](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/4844091f09ad4dce9b00f2c54b5a9fce).
Tail ZIP 3079008 bytes, SHA256
`96151dfac1721035bc9d3213c80054bd064a517df1a1e1d6da4186906e5ab149`,
сохранён в `artifacts/experiments/maxvit-576-fusion-posdice-threshold-tail/`
вместе с VAL NPZ на 2353 строки. Оба ZIP прошли CSV coverage/order, 1890 PNG L/0–255
и native-size validation. Строгая проверка воспроизведения подтвердила
**одинаковые CSV bytes и все 1890 декодированных PNG arrays**; доказательство —
`raw_tail_reproduction_verification.json` в tail-каталоге. Из этой проверки
не извлекались признаки/распределения test для выбора параметров.
Raw source bundle `artifacts/releases/maxvit-576-fusion-posdice/` из commit
`1126980` остаётся замороженным релизом этого completed base; он не объявлен
релизом текущей MoE-политики. Raw best/last остаются сохранены на Mac.

## Завершённые matched warm follow-ups и обучаемый ROI

[Три matched warm run](maxvit_loss_recipe.md) завершили по 6 эпох в порядке
**v5-core → single-head control → family MoE2**. Каждый независимо начинал
с той же base EMA12/eec0137…, seed42, 6×16 000, LR3e-5 всех параметров,
EMA0.99; initial AIC точно повторила base **0.8489271396621427**, delta0.
У raw MoE лучшими стали EMA6/last6: AIC **0.8519618779624286**,
Dice **0.785610128430505**, FPR **0.06944444444444445**, gates **0.9/0/0**.
Его own ZIP 3 929 248 bytes, SHA256
`238c3ce7f1ad9ac6dbb69fdb2dae134b6472af6c0b59b3ea9d31dad54dc36af0`,
проверен и сохранён в `artifacts/experiments/maxvit-576-fusion-posdice-warm-moe/`.
[Comet обучения MoE](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/854428d7ca6444f2973f3a1937135dcf),
[MoE-рецепт](maxvit_moe_recipe.md). Выше расположен его отдельный frozen-экспорт
с новой политикой; он не меняет веса и не имеет собственной trained epoch.

Warm ROI A448 завершил **6/6**, best=last6 AIC **0.7721093067698639**,
Dice0.6824509304816755, FPR0.1111111111111111, gates0.9/0/0.
ZIP и все малые metadata скачаны/проверены; losing weights не скачаны.
B384 после первой совместной VAL получил AIC0.8783972196300925,
Dice0.7918974755501476/FPR0.013888888888888888, но в epoch2 остановился
на nonfinite-gradient guard. Сохранены best/last1, history1/6;
полного результата B пока нет и промежуточный ZIP не создавался.
Нужны TRAIN-only диагностика и восстановление, guard не отключается.
Обе модели получают ту же base EMA576,
затем 6×16 000 каждая; B учится на native crops, выбирается по совместной
native A+B VAL, глобальный classifier фиксирован у A. Один self-contained B
checkpoint содержит обе модели. [Рецепт](trained_roi_recipe.md),
[инференс без повторного обучения](reproduce_stage2.md).

Реальный CPU-preflight на parent EMA12/sourcee98 проверил обе геометрии:
только 22 relative-position tables 35×35→27×27/23×23 изменяют размер,
**606 остальных tensors побитно совпали**, оба forward конечны.
A448 **52.133554752** + B384 **37.093523712** = **89.227078464 GFLOPs**.
JSON `artifacts/final-metrics/maxvit-roi-warm-preflight.json` также сохранён
в Comet base; GPU, данные и скачивания для preflight не использовались.
Это проверка переноса, не train/VAL результат ROI. Общий synthetic suite
перед deploy: 174 tests, 170 PASS/4 CUDA skip.

Подготовлен отдельный [stage2-focus](maxvit_stage2_focus_recipe.md), source
`5b41560`: тот же warm-single от base EMA12, только sampling stage2 fraction
0.75→0.99 (остаётся 1% stage1). **Не запущен, результатов нет**; возможен
после ROI и frozen robustness audits при достаточном остатке общего лимита $20.
Резерв по текущему темпу — 46–48 минут и около $0.35.

Старая очередь отменена и её процессы/таймер удалены; EXIT-trap0 обозначает
последний статус до отмены, **не выполнение снятых шагов**. B4 soup, десять
expert-политик и три B4 tail-проверки не запускались. Готовый MaxViT finisher
завершился exit0, создав raw/tail артефакты выше.

## Предыдущие ориентиры и ограничения сравнения

| Завершённый вариант | Best stage2 VAL AIC | Статус |
|---|---:|---|
| B4 baseline10 | 0.7133679440795548 | Best8, best/last и ZIP сохранены |
| B4 single warm6 | 0.7254006577463293 | Best5, прежний контроль |
| Frozen warm-single@832 | 0.731650429792479 | Те же EMA5; input832/порог0.975, предыдущий лидер |
| Official-negative warm6 | 0.7243904108832353 | Ниже warm-single; losing weights не скачаны |
| B4 lightfreq10 | 0.11005136795874215 | Last10 .09899022750749163, причина слабой траектории не установлена |
| Frozen B4 ROI448+640 | 0.6947031426557208 | Ниже родителя768; не обучался на crops |

[Три frozen B4 проверки](frozen_inference_experiments.md),
[paired scene bootstrap832](resolution_roi_validation.md),
[lightfreq diagnostic](lightfreq_diagnostic.md). CI прироста832 включает 0;
многократный выбор по одному holdout сохраняет selection optimism. Peer
stage1-trained v5 ancestry/фактические TRAIN manifests не подтверждены:
пул stage1 пересекает 92 из 156 stage2-VAL сцен, что само по себе не доказывает
TRAIN leakage конкретного peer run. Эти веса не подключались к нашему holdout.

Все метрики ниже — разрешённая train-validation, не leaderboard. Один frozen
manifest и objective сохраняются; test используется только для финального
инференса/форматной проверки, без обучения или подбора. Comet project —
`aiijc26-slava-stage2-eda-moe`.

## Проверка порога площади на сохранённой stage2 validation

Без нового model forward проверен заранее заданный min-area grid
`[0, 0.0101, 0.0125, 0.015, 0.02, 0.03, 0.05]` на per-image CSV native
baseline replay. Mask/class thresholds фиксированы на 0.95/0. Все 2 353
строки относятся к прежней stage2 train-validation; test не читался.

| Min area | AIC | Dice positive | FPR clean |
|---:|---:|---:|---:|
| **0** | **0.7133658304** | **0.5999633461** | 0.1203703704 |
| 0.0101 | 0.6050978726 | 0.4611677567 | 0.1203703704 |
| 0.0125 | 0.5909253518 | 0.4381196649 | 0.0925925926 |
| 0.015 | 0.5666245737 | 0.4100436310 | 0.0833333333 |
| 0.02 | 0.5237429154 | 0.3609947073 | 0.0462962963 |
| 0.03 | 0.4377719109 | 0.2817122636 | 0.0185185185 |
| 0.05 | 0.2805954117 | 0.1633173241 | 0.0046296296 |

Порог площади выше 1% действительно может уменьшить FPR, но здесь теряет
слишком много настоящих маленьких правок. Лучший вариант — прежний min-area0;
его baseline submission уже сохранён. Непринятые точки grid не являются
отдельными submission-политиками. Пороги площади до 1% не устраняют false
alarms по определению AIC и могут только понизить положительный Dice.
Исходные per-image stats и SHA/результаты сохранены в
`artifacts/final-metrics/baseline-area-policy-sweep.json`.

По текущему указанию пользователя для каждого эксперимента создаётся один
submission ZIP после полного завершения его run, по лучшему validation
checkpoint этого run и его сохранённым порогам. Внутри обучения сохраняются
checkpoints; промежуточные эпохи не запускают новый test inference/ZIP.

Все запуски используют один index.csv: SHA256
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
SHA256 группового разбиения полного metadata:
`c6a0ca640a9082437be5f58166c8ffd8f9829807a3fe3210bd080454d7560599`.
Манифест содержит 44 596 примеров: train 41 232, val 3 364; групп 12 886,
пересечений train/val нет. Основная objective-validation: 1 921 stage2 edits
из 156 scene-групп и 432 clean-originals этих же held-out групп. Stage1 val
512 positives, 256 official negatives и 243 clean-originals логируется отдельно.

RGB-аудит 10 553 декодируемых originals обнаружил 2 906 повторов пиксельных
SHA256, пересечений между fold нет. Единственный повреждённый stage1 train
original исключён и задокументирован в EDA; его edits и группа сохранены.

## B4 @768, один decoder

[Comet experiment](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/cd49c66e2d044a7bb62b71c4164cb4a2).
Рецепт: 10 epochs × 12 000 sampled images, batch8, BF16/channels-last,
LR2e-4, EMA0.99, ожидаемые 75% stage2/30% clean. Пороги и checkpoint выбираются
только по stage2 validation. Промежуточные числа не определяют итоговый выбор.

| Epoch | AIC | Dice positive | FPR clean | Mask threshold | Class threshold | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.45679 | 0.35406 | 0.35648 | 0.70 | 0.00 | 390 |
| 2 | 0.60436 | 0.50821 | 0.25463 | 0.80 | 0.30 | 435 |
| 3 | 0.63238 | 0.51669 | 0.18519 | 0.90 | 0.40 | 478 |
| 4 | 0.67796 | 0.56303 | 0.14815 | 0.90 | 0.00 | 446 |
| 5 | 0.70010 | 0.58143 | 0.12037 | 0.90 | 0.00 | 375 |
| 6 | 0.69255 | 0.60219 | 0.18519 | 0.85 | 0.30 | 390 |
| 7 | 0.70215 | 0.58843 | 0.12963 | 0.95 | 0.00 | 376 |
| 8 | 0.71337 | 0.59997 | 0.12037 | 0.95 | 0.00 | 374 |
| 9 | 0.71198 | 0.60688 | 0.13889 | 0.95 | 0.00 | 371 |
| 10 | 0.70862 | 0.60202 | 0.13889 | 0.95 | 0.00 | 374 |

Первый Dice: PS 0.41064, FLUX dev 0.34349, FLUX fill 0.30668.
По площадям stage2 GT: <1% 0.13221, 1–5% 0.41608, ≥5% 0.48925.
FPR official-stage1 negatives 0.42578. К пятой эпохе Dice для правок <1%
вырос до 0.31955; они остаются трудной подгруппой. Полные значения epoch5:
AIC `0.7001019149824812`, Dice positive `0.5814342802858441`, FPR clean
`0.12037037037037036`, Dice <1% `0.31954567933911765`. Пороги и длительность
этой эпохи в данную запись не переносились; прочерки не означают нулевые значения.

## Проверка baseline inference и неопределённость validation

Baseline EMA epoch8 повторно оценён на тех же 2 353 native-size stage2 val
строках при сохранённых mask/class/min-area порогах 0.95/0/0. Batch1,
`cudnn.deterministic=False`, `cudnn.benchmark=False`, BF16/channels-last:
AIC **0.7133658304295752**, Dice positive **0.5999633460871314**, source FPR
**0.12037037037037036**. Исходная batch8/deterministic=True validation имела
AIC 0.7133679440795548; delta **−2.113649979595955e−6**. Проверенный переход
backend не объясняет значительное расхождение с внешним результатом.
Остальные backend-комбинации пропущены после совпадения первой в пределах
заранее заданного допуска; равенство каждого PNG не утверждается.
[Comet replay](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/b0ad6fca1bc74429866708209df9d840),
[подробный аудит](metric_inference_audit.md).

Сообщённый пользователем public AIC **0.5369753315822737** записан только
как внешний результат. Он не используется для выбора checkpoint, порогов,
sampler или победителя экспериментов; test RGB и prediction distributions
не участвовали в диагностике.

432 clean-файла содержат 170 уникальных RGB в 156 сценах.
[Совместный scene-bootstrap](validation_uncertainty.md), 2 000 draws/seed42,
даёт 95% CI row-macro AIC **[0.676545, 0.750042]**. Он условен на фиксированные
веса, выбранную эпоху и пороги; оптимизм их выбора на том же единственном
holdout и сдвиг clean-домена не покрыты. Alternate RGB/scene macro не заменяют
прежний row objective. Дедупликация только clean меняет AIC лишь на +0.000893910.

## MoE и аппаратная проверка

Профиль single-head показал около 74 ms/step на последовательную EMA при
~69 ms forward и ~48 ms backward. FP32 EMA переведена на групповые
`foreach_mul_` → `foreach_add_` и копирование integer buffers; порядок арифметики
сохранён. Для низкой точности, несовпадающих dtype и общих floating storage
остаётся старый путь. CPU-проверка 50 меняющихся обновлений с BN/SRM/counters
побитно совпала. На обучающем сервере RTX4090 прошли все три теста
`tests/test_model_ema.py`, включая CUDA FP32: после каждого из 50 меняющихся
обновлений все параметры и buffers побитно совпали со старой реализацией
(`torch.equal`), dtype сохранены. Проверены также fallback для низкой точности,
общих storage и преобразования dtype. Baseline завершён с прежней реализацией,
загруженной в его процесс в начале обучения.

Два PS/stage1 и FLUX experts используют общий encoder и clean/fake classifier;
RGB router выбирает один decoder. Запуск следует после single-head на том же
manifest, sampler/seed и аугментациях. [Comet MoE](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/37149ce9150843969c759c482759d558).
Cold-run остановлен после 6 полных эпох; best6 имеет AIC0.6912042385055028,
Dice0.5617665989265426, FPR0.10185185185185185, mask/class/min-area
0.65/0.7/0. Его последующие попытки epoch7 не дали нового checkpoint.

Последняя ordinary BF16/batch8 попытка на56007062 с fail-fast guard успела
напечатать loss0.9842 на step4 и1.0495 на step21, затем завершилась exit1:
`RuntimeError` nonfinite total gradient norm в `clip_grad_norm_`. Исходные
best/last6 защищены, epoch7 не сохранён. Это подтверждённая повторная числовая
ошибка; guard сохраняется включённым. Последующая 128-step TRAIN-диагностика
разделила два случая: настоящие NaN/Inf gradients у raw/restored-optimizer
и переполнение FP32 L2 norm при конечных отдельных gradients в двух других
случаях. FP64 fallback исправляет только второе; remedy для первого не доказан.
[Разбор диагностики и ограничений](resume_nan_diagnostic.md).

Frozen best6 EMA checkpoint SHA256:
`5e7955612a48676fa6ce8c2fba15bed23447d05eb8891482b473ac2a2627cdff`.
После завершения cold-эксперимента на доступных полных эпохах создан,
валидирован и привязан к Comet один ZIP:
`artifacts/experiments/b4-768-moe/b4-768-moe.zip`, SHA256
`8a3e2cce959e502d379abdbd80e64bc7637e4b917d2758a7a66aba973b2d8073`.
ZIP сохранён на Mac; test использован только для frozen inference.

Strict B4@768 model forward с одним выбранным decoder — 84.015902 GFLOPs.
Полный путь до PNG на H100 80 GB пока не измерен. Для воспроизводимого замера
подготовлен scripts/benchmark_final.py; он использует только stage2 validation,
точные EMA/precision/layout/thresholds checkpoint и логирует результат в Comet.

### Проверка benchmark

Офлайн CPU smoke `tests/test_benchmark_final.py` прошёл: проверены выборка
только из stage2 validation, совпадение SHA256 manifest, загрузка EMA,
классификационный gate, native-размер и значения 0/255 PNG, отдельный FLOPs
каждой выбранной головы. На CPU поля соответствия времени H100 остаются `null`.

На том же Vast-сервере через `inspect.signature(Experiment)` проверен
установленный Comet SDK **3.58.8**. Все 12 текущих именованных аргументов
конструктора в `benchmark_final.py` присутствуют в его сигнатуре:
`project_name`, `workspace`, `auto_metric_logging`, `auto_param_logging`,
`auto_output_logging`, `log_code`, `log_env_details`, `log_env_host`,
`log_env_gpu`, `log_env_cpu`, `log_git_metadata`, `log_git_patch`.
Неподдерживаемый `log_env_variables` удалён. Эта проверка не создаёт
`Experiment`, не выполняет авторизацию и не читает `.env`.

Аппаратные измерения полного пути до PNG ещё не выполнены. Успешные CPU smoke
и CUDA-проверка EMA не подтверждают дедлайн 50 ms на H100 80 GB.

## Расходы и источники

Всё обучение и полные данные находятся на Vast; локально только bounded EDA,
smoke, небольшие submissions и сохранённые checkpoints. Текущий RTX4090
`56007062` стоит **$0.442222/h**, включая 60 GB диска. Исходный сервер
`55984244` за $0.701389/h и неудачный промежуточный `56009384` за $0.47/h
удалены 15 октября около 06:31–06:34 UTC после проверки сохранённых данных.
Подготовленные 61 601 training-файлов на текущем сервере проверены по SHA256;
best/last исходного baseline скачаны на Mac и сверены с серверными SHA256.

В ночь 14–15 октября перенос прервался: один native-copy завершился rsync
authentication error, другой не передал данные. С 23:56 до примерно 06:30 UTC
approval service возвращал HTTP403 и блокировал также остановку неработавшего
инстанса. Новое обучение за это время не выполнялось; неудачный GPU оставался
оплачиваемым до восстановления доступа. После восстановления лишние серверы
удалены, а текущий перезапущен с сохранёнными подготовленными данными.
Лимит всех расходов **$20**; оценка около **$7** на 07:15 UTC включает этот
простой, storage и переносы, а не является выпиской точного биллинга Vast.
Повторный сценарный расчёт на13:33 UTC даёт около **$13.18**;
осторожный вариант с обоими новыми серверами, начисляемыми уже с начала
сессии, и дополнительным резервом$1 — **$16.30**. В нём к17:00 ожидается
$17.82. Начало двух новых аренд не подтверждено доступными ответами API,
поэтому это сценарии, не точный счёт. Старый сервер после23:25 учитывается
по disk-only. Расчёт сохранён в `artifacts/final-metrics/rental-cost-scenarios.json`.
Окончательная оценка и очистка текущего инстанса фиксируются после скачивания
результатов. Старые записи о ценах ниже описывают хронологию поиска.

## Подготовленные проверки тёплого старта и submission

Пользователь предложил инициализировать experts обученной одиночной моделью.
Для отделения специализации от дополнительных update сравниваются одинаковые
6-эпоховые single/MoE запуски от одного baseline EMA, LR5e-5 и прежние data/augs.
Native zero-step AIC проверяется при порогах parent до обучения. Изоляция storage
и разные градиенты при forced-family batches подтверждены синтетически. На
RTX4090 прошли все шесть warm-start/zero-step тестов, включая CUDA FP16/BF16,
оба варианта forensic stem и mixed routes. На момент подготовки этих проверок
реальное дообучение ещё не запускалось; теперь оба warm-run завершили 6 эпох.
Тогда локальный набор содержал 48 tests, 44 PASS, 4 SKIP (3 CUDA, optional datasets).

### Завершённый warm-single: 6/6

[Comet warm-single](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/6c098665dfe94c3fbc0f0ad58e876be8).
Локальные metadata: `artifacts/experiments/b4-768-single-warm/`
(`history.json`, `best.json`, `initial.json`, `comet.json`). Начальная native
validation в точности повторила baseline EMA epoch8: AIC 0.7133679440795548,
delta 0. Все 6 эпох завершены по прежнему manifest, 6×12 000 samples,
LR5e-5, batch8, EMA0.99, base-аугментациям и прежним sampler-массам.

| Epoch | Native stage2 AIC | Dice positive | FPR clean | Mask / class / min-area |
|---|---:|---:|---:|---|
| 1 | 0.7022144479167303 | 0.5950378968817100 | 0.14351851851851852 | 0.95 / 0 / 0 |
| 2 | 0.7162785079383437 | 0.6179335670648124 | 0.14814814814814814 | 0.90 / 0 / 0 |
| 3 | 0.7109516302732853 | 0.5987042515188603 | 0.12500000000000000 | 0.95 / 0 / 0 |
| 4 | 0.7229487812980747 | 0.6229918687364215 | 0.13888888888888890 | 0.90 / 0 / 0 |
| **5, best** | **0.7254006577463293** | **0.6042090842186890** | **0.09259259259259259** | **0.95 / 0 / 0** |
| 6, last | 0.7248334041548722 | 0.6013923323265234 | 0.08796296296296297 | 0.95 / 0 / 0 |

Прирост best AIC к исходному baseline — **+0.012032714** на том же holdout;
FPR снизился с 52/432 до 40/432, mean Dice вырос на 0.004242748. Это небольшой
validation-прирост, переносимость на другой домен не проверена и public-best
не заявляется. Dice edits <1% у best — 0.339991578 против baseline 0.359328796:
улучшение общей AIC не означает улучшения этой трудной подгруппы. Bootstrap
оговорки выше сохраняются; независимая парная оценка улучшения не выполнена.

Лучший и последний checkpoints скачаны на Mac и сверены по SHA256:

| Файл внутри `artifacts/experiments/b4-768-single-warm/` | SHA256 |
|---|---|
| `best.pth`, epoch5 | `ab79781587ba17e1d55f567ba89a2221163076a9d7e71dffdbbb18593dda035a` |
| `last.pth`, epoch6 | `742eb545484b417e852aa717891dfa373a6249ffa9fca664ad6738bdd4a4af86` |

После завершения run его best epoch5 EMA с сохранёнными порогами экспортирован
в `artifacts/experiments/b4-768-single-warm/b4-768-single-warm.zip`.
SHA256 ZIP: `64a1e6b6e3af3f380875dcbb828593473d49ca893de4fb13497a7c3a3c72e84d`.
Сохранённый `.validation.json` подтверждает 1 890 строк / 1 890 отдельных PNG,
точное покрытие и порядок, mode L, бинарность 0/255 и native-размеры;
`.zip.comet.json` связывает ZIP с этим best SHA и тем же Comet run. Test
использован только для frozen inference. Более ранний ZIP epoch2 подготовлен
до уточнения политики и не является итоговым артефактом этого завершённого run.

### Завершённый warm-MoE: 6/6

Две головы инициализированы тем же baseline EMA; initial native AIC
0.7133675319497944, delta к parent около−4.1e−7.
[Comet warm-MoE](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/1d6795d2dfd44d5baba4027c7bc52feb).

| Epoch | Native stage2 AIC | Dice positive | FPR clean | Mask / class / min-area |
|---|---:|---:|---:|---|
| 1 | 0.4005569620594672 | 0.25626973098022615 | 0.08333333333333333 | 0.80 / 0.1 / 0 |
| 2 | 0.3996900550692673 | 0.25628957032886720 | 0.09259259259259259 | 0.60 / 0 / 0 |
| **3, best** | **0.7131087429660858** | **0.6206356988080257** | **0.16203703703703703** | **0.95 / 0 / 0** |
| 4 | 0.7117387711437776 | 0.6160645391223270 | 0.15740740740740740 | 0.95 / 0 / 0 |
| 5 | 0.7109365641263139 | 0.6173524116815129 | 0.16203703703703703 | 0.90 / 0.3 / 0 |
| 6, last | 0.7107326035573341 | 0.6170448805942390 | 0.16203703703703703 | 0.95 / 0 / 0 |

Router accuracy0.849568 у best измерена на positives двух этапов, не stage2-only.
Ранний провал FLUX восстановился к epoch3 без нового BN-fix; тогда же
аномальная EMA variance последнего блока expert1 вернулась к обычному масштабу.
Это временная связь, а не доказанная причина. Числа/ограничения сохранены в
[warm-MoE diagnostic](warm_moe_diagnostic.md); отдельные веса epoch1 не сохранены.
До posthoc best hard-route MoE не превосходит baseline AIC0.71336794408 или
matched warm-single AIC0.72540065775. Политики ещё не откалиброваны.

Best3 EMA checkpoint SHA256:
`646ef390de43c26cad6dd17dc7aa38e5a6f0ea7f0ce94dbe3abd7bec1ebf385e`.
После завершения всех 6 эпох его saved thresholds использованы для одного
валидированного/Comet-logged ZIP, сохранённого на Mac:
`artifacts/experiments/b4-768-moe-warm/b4-768-moe-warm.zip`, SHA256
`a5641b8092fdabc5e0eae1428461a6eab012208bc46d6fc8a0415717e35da739`.

### Завершённый official-negative warm-control: 6/6

[Comet official-negative control](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/9cc46d0ebf31462eb60057147d380032).
Тот же baseline EMA epoch8, manifest, 6×12 000 draws, LR5e-5, batch8,
EMA0.99 и base-аугментации. Меняется только доля official negatives внутри
stage1-negative страты: 0.5, то есть ожидаемые 3.75% всех draws вместо 0.406%.
Локальные `initial.json`/`split.json` подтверждают тот же SHA manifest и
начальный AIC **0.7133679440795548**, delta 0 к parent.

| Epoch | Native stage2 AIC | Dice positive | FPR clean | Mask / class / min-area |
|---|---:|---:|---:|---|
| 1 | 0.7110955090301053 | 0.6033249861776923 | 0.13425925925925927 | 0.95 / 0 / 0 |
| 2 | 0.7164131023940373 | 0.6064913032922007 | 0.12500000000000000 | 0.95 / 0.2 / 0 |
| **3, best** | **0.7243904108832353** | **0.6227185497047477** | **0.13425925925925927** | **0.95 / 0 / 0** |
| 4 | 0.7220464376729190 | 0.6216529332376546 | 0.13888888888888890 | 0.95 / 0 / 0 |
| 5 | 0.7233656860512077 | 0.6236113066276815 | 0.13888888888888890 | 0.95 / 0 / 0 |
| 6, last | 0.7203335351888510 | 0.6215333901220357 | 0.14351851851851852 | 0.95 / 0.2 / 0 |

Best AIC ниже warm-single на **0.0010102468630940331** на том же holdout:
Dice выше, но source FPR также выше. Это наблюдение не подтверждает
самостоятельное улучшение objective или переносимость на другой домен.
История всех шести эпох сохранена в
`artifacts/experiments/b4-768-single-warm-officialneg/history.json`, SHA256
`06277660254cd1972e713671cce647f19c33490cb7935b6d08009d3f128f8f7e`.

Best3 EMA checkpoint остаётся на сервере, SHA256
`22217a2d7a1ac2066debdffe4574db84e67653c0f8279829cebabdd1e8fb4cda`.
Веса этого не выигравшего контроля на Mac не скачаны. После завершения run
его frozen best submission создан и привязан к тому же Comet около 09:22 UTC.
На Mac скачаны только небольшие JSON и
`artifacts/experiments/b4-768-single-warm-officialneg/b4-768-single-warm-officialneg.zip`
(1 536 955 bytes), SHA256
`ef583b662fa33c87172da31ae136d3a8ed3ce1c0c967442f61b1bb8428732f1f`.
Локальный `.validation.json`, SHA256
`64a6a8cf3e927f1d100b271a7f036d70357f20e3ba13966a8eb4fc7bdb3b1fa8`,
подтверждает 1 890 PNG, точное покрытие/порядок, L/0–255 и native-размеры.
SHA ZIP и validation совпали с `.zip.comet.json`; test использован только для
frozen inference, не для оценки гипотезы.

### MaxViT@512: остановлен в epoch2

После завершившегося ошибкой cold-MoE resume в08:15 UTC запущен
`scripts/train_final_maxvit.sh`. Первая эпоха около08:21 UTC:
**AIC0.37220012347003567**, Dice0.2667098239622024, FPR0.38425925925925924.
В epoch2 после step821 run остановлен по nonfinite total gradient norm;
новой эпохи не сохранено. Это прерванная попытка из запланированных 10 эпох,
а не полный бюджет сравнения. Её best1 ZIP сохранён отдельно; losing weights
на Mac не скачаны. Рецепт использует `tu-maxvit_tiny_tf_512.in1k`,
ImageNet initialization и `--encoder-normalization`, добавленный в commit
`c4ba2b5`. Dataset сохраняет legacy ImageNet mean/std, а внутри модели перед
forensic stem применяется аффинное преобразование к ожидаемым TF mean/std
`(0.5, 0.5, 0.5)` / `(0.5, 0.5, 0.5)`. Флаг сохраняется в checkpoint args и
восстанавливается predict/eval/benchmark; warm/resume с несовместимым флагом
отвергается. Метаданные preprocessing берутся из локального registry.

Для старых B4 checkpoint отсутствие флага означает `False`: дополнительного
преобразования нет, state keys сохранены. CPU-регрессия на загруженном
warm-single best при размере32 подтвердила побитно прежнее поведение B4.
Эта проверка не подтверждает итоговую точность MaxViT или H100 latency.

### Завершённый B4 lightfreq и совместный MaxViT-рецепт

`scripts/train_final_lightfreq.sh` запустил B4@768 single-head с ImageNet
в 09:22 UTC: те же 10×12 000, sampler и manifest, только stage2 frequency
augmentation заменена на JPEG85–100 p0.2 без blur/noise/downscale. Все10 эпох
завершены с best5 AIC0.11005136795874215; это отрицательный результат одного
seed, причинный вывод об аугментациях не делается.

Ранее планировалась whole-model soup с коэффициентом0.5 между EMA
warm-single и official-negative control. Этот будущий эксперимент снят
с исполнения при переходе к MaxViT; результатов soup нет.

Завершённый fresh-рецепт `scripts/train_final_maxvit_fusion.sh`:
MaxViT-T@576, UNet widths `(64,32,16,8,8)`, отдельная SRM/Bayar decoder-fusion,
positive-only Dice и stage2 lightfreq, 16×16 000 draws. Это совместная проверка
исторически мотивированного рецепта, без старых stage1-trained weights и без
претензии выделить вклад каждого изменения. Source `3531a24` отправлен и
получен GPU-сервером. Статический полный model forward: **93.005325888 GFLOPs**,
**30 887 835 параметров**. В 09:19 UTC CPU-preflight на Vast загрузил ImageNet
из существующего кэша офлайн и получил конечные outputs без GPU/скачивания.
Полное обучение завершило16 эпох; checkpoint и артефакты приведены
в начале отчёта. H100 timing не измерен.

Присланные образцы submission содержат 1 890 строк img_path/prediction_path;
формат соответствует predictions/<stem>_pred.png и текущему aic.predict. Прочитаны
только CSV и оглавление ZIP, маски образца не использовались для выбора модели.
SHA256 template CSV: 57582352ae66652181202a5a8f7b2791e4e9868927c66adc49b7af8def4d75d7.
После freeze весов/порогов полный stage2 test проходит финальный inference,
валидируется и готовый ZIP скачивается на Mac. Test-данные на Mac не скачиваются.

Дорогой H100 не арендован по пожеланию пользователя. SSH к hse-hpc не ответил;
H100 80 GB deadline остаётся неподтверждённым. Для следующего обучения найден
RTX4090 около $0.4833/h с 60 GB; перенос подготовленных 19 GB оценивается в
$0.124 трафика. Это историческая оценка предложения до завершённого переноса;
актуальный сервер/цена указаны в разделе расходов выше. Лимит всех расходов $20.

Завершённый baseline: лучший checkpoint epoch8 AIC0.7133679440795548; last epoch10 AIC0.7086223829832987. Оба сохраняются на сервере до окончательного сравнения.

Таймеры отдельных train-фаз зависят от CUDA synchronization; по ним нельзя утверждать ускорение всего шага. Текущая wall throughput: baseline около40, MoE около39 images/s. Индексирование feature[indices] сохраняет channels-last (проверены actual B4/stem/BF16 decoder strides); layout patch не нужен.

Первый MoE epoch1: AIC0.4238278112483634, Dice0.32062611842512523,
FPR0.375. Router accuracy0.6884504726674887 по всем размеченным positives
(stage1+stage2), доли маршрутов по всей val 0.48246/0.51754. Это ранняя
метрика: полный single baseline 0.71337 сравнивается с законченным MoE,
а не с этой первой эпохой. Прикладной hard route уже используется на val.
Для будущего переноса подготовлены SHA25661,601 training-файлов; .env не
хешируется и не просматривается, переносится только как файл авторизации.

## Baseline submission, 15 октября ~02:03 Moscow

По запросу пользователя baseline веса/пороги зафиксированы по epoch8 val.
Официальный test ZIP скачан только на сервер для RGB inference; проверен
SHA256 ac7bb9d8e44a2c4305a3ac326e497e45fb7218c434f0cdfd4c8a4a701203c225.
При batch1/EMA/BF16/channels-last создан и скачан artifacts/baseline/baseline-stage2.zip
(1 594 104 bytes). SHA256 ZIP: 7d21f7e13a1c404ec21d1e781113445851cad6d51bebe4c7fe81acaafa4cd032.
SHA256 checkpoint: bff8a48d0b409d0cfc1b4ccc472f31ffece96c7bda15012ff3849f47dc07d5e0.
Проверены 1 890 отдельных PNG L/0–255 native-size и точное покрытие/порядок CSV;
CSV img_path/prediction_path полностью совпадает с предоставленным образцом.
Test использован только для inference; никаких GT или выводов для изменения
модели/порогов из test не получено. Выбор итогового победителя остаётся по val.

Пользователь явно попросил пропустить проверку лимита 50ms на H100. Ни H100,
ни RTX benchmark для проверки лимита не запускаются; платная аренда для замера
не требуется. Подготовленный benchmark-код остаётся для возможного будущего использования.


## Перенос 15 октября и следующие контроли

По просьбе пользователя обучение MoE прервано в незавершённой эпохе 7.
Последний полный checkpoint — epoch6, AIC0.6912042385055028; сохраняются raw
model, EMA, optimizer, scheduler и история. Старый Vast55984244 остановлен
14 октября около23:25 UTC: compute$0.7013889/ч заменён disk-only$0.0347222/ч.
Новый Vast56007062: RTX4090, 60GB disk, **$0.4422222/ч**. Подготовленные train
данные, frozen baseline и test-архив переносятся native Vast copy; Mac
датасеты не получает. Все61601 training-file byteSHA и checkpointSHA должны
сойтись перед удалением источника. `.env` копируется без чтения; deploy-key
копируется с разрешения пользователя, права600.

Продолжение MoE сохраняет исходный Comet key и тот же manifest/optimizer/LR
schedule. Старый checkpoint не сохранял RNG воркеров и sampler: перенос
не является побитно тождественным непрерывному обучению. Частичные шаги
эпохи7 отбрасываются. Код `scripts/resume_final_moe.sh` использует encoder
weights none, поэтому дополнительного скачивания при возобновлении нет.
Последующая guarded попытка на56007062 завершилась nonfinite-gradient ошибкой;
эти настройки описывают план/попытку resume, а не успешное завершение epoch7.

После пилота завершены контроль single-head warm и MoE warm от одной
**baseline EMA epoch8**,6×12000,LR5e-5, одинаковые split/seed/аугментации.
Завершённый отдельный warm single-control меняет только баланс official/source
негативов внутри stage1-negative страты: official получают3.75% всех draws
вместо0.406%, остальные массы неизменны. Проверка мотивирована TRAIN
аудитом редкости official-negative examples, не анализом test/внешнего score.

После полного завершения каждого run выбирается его лучший checkpoint по
validation. Для этого завершённого эксперимента создаётся один native testZIP:
saved validation
thresholds → RGB inference batch1 → проверка CSV/order/fullcoverage/PNG
L0/255/nativegeometry → Comet asset. По текущему указанию пользователя ZIP
не создаются для каждой эпохи или промежуточного checkpoint.
`prepare_final_submission.sh` запрещает перезапись предыдущих ZIP. Ранее
запрошенный baseline ZIP сохранён как исторический артефакт. Test используется
только для frozen inference; его статистики не служат выбору моделей и параметров.

Локальные проверки после добавления controls/resume:54теста,50PASS/4SKIP
(CUDA/optional dependency cases). CPU regression восстановления проверяет
тот же Comet key, продолжение epoch1→2, optimizer step2 и историю.
