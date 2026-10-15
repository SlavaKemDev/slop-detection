# Завершённые frozen policies MaxViT576 MoE: replay и неопределённость

15 октября 2026. Шесть policies завершены; лучшая точечная оценка —
`rgb_calibrated`, **AIC0.8782086519548886**. Прирост против прежнего hard RGB
router — всего **0.000216197**, против fixed probability mean — **0.000020400**.
Оба парных scene CI включают ноль; устойчивое преимущество калибровки не установлено.
Это оценки разрешённой train-validation, не результат конкурсного test.

## Входы и проверка

Источник — полностью завершённый six-epoch
`maxvit-576-fusion-posdice-warm-moe/best.pth`, EMA epoch6, SHA256
`88acdb07116cedd83ba80b3243bc0fdd48a2ee97e77deb8c242e884cb93bf729`.
Аудит весов не загружает: lineage взят из сохранённого `comparison.json`.
Использованы пять cached native VAL NPZ и этот JSON из
`artifacts/experiments/maxvit-576-moe-small-mask-posthoc/`.
Недостающие `soup05_validation_stats.npz` и `probmean05_validation_stats.npz`
докачаны отдельно, примерно по0.6MB. SHA256/bytes всех шести дополнительных
файлов совпали с server-source manifest;
`additional_artifact_verification.json` сохраняет список проверок.

Frozen manifest SHA256:
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
Во всех пяти NPZ точно совпали порядок `img_path/group/label/source/kind`
и GT-area с index. Все numeric arrays конечны и в[0,1], Dice/area имеют
shape2353×23. Полный stage2 VAL: **2353 rows =1921 edits +432 source-clean,
156 scene groups**; group/image пересечений между train/VAL в manifest нет.

Все шесть выбранных AIC/Dice/FPR воспроизведены с **нулевой численной ошибкой**
через shared production gates/objective и независимый direct-row replay.
Для calibrated policy столбец Dice/area выбирается исключительно сохранённым
**predicted RGB route**, не семейством редактора/GT. Original scalar reference
с legacy gates0.9/0/0 также воспроизведён точно:
AIC0.8519618779624286, Dice0.785610128430505, FPR0.06944444444444445.
Новых порогов, моделей или submission policies этот CPU-аудит не выбирал.

## Сравнение policies

Все policies используют `keep_small_masks=True`, class threshold0.99,
min-area0. Class gate сохраняет candidate masks строго меньше1% native площади;
эта площадь отличается от GT-area в subgroup-таблицах.

| Policy | Mask threshold | Positive Dice | FPR /432 | AIC | GT<1% Dice |
|---|---:|---:|---:|---:|---:|
| RGB hard | 0.50 | 0.782519208 | 0/432 | 0.877992455 | 0.539400 |
| Head0 | 0.65 | 0.778179912 | 0/432 | 0.875254418 | 0.529663 |
| Head1 | 0.35 | 0.782647335 | 0/432 | 0.878073099 | 0.541772 |
| Decoder weight soup0.5 | 0.40 | 0.782180282 | 0/432 | 0.877779077 | 0.538838 |
| Probability mean0.5 | 0.40 | 0.782830321 | 0/432 | 0.878188252 | 0.539981 |
| RGB calibrated | expert0=0.65, expert1=0.50 | 0.782862743 | 0/432 | **0.878208652** | 0.539845 |

`Head0/Head1` — один постоянно используемый decoder/head с общим encoder;
`decoder soup0.5` усредняет только decoder/head tensors. Probability mean
вычисляет shared encoder один раз, затем обе головы; строгий synthetic
model profile97.448472128 GFLOPs, против примерно93.0053 у routed/single-head
policies. Это не отдельная пара полных576 models. H100 latency не измерена.
Подробности реализации — [recipe](maxvit_moe_posthoc_recipe.md).

Все шесть best FPR равны нулю на **наблюдавшихся source-clean**, но это не
population FPR=0. Ранее установлено, что432 clean paths представляют170
уникальных RGB и156 сцен; повторные clean/edit варианты зависимы.

## Что предсказывает RGB router на stage2 VAL

Здесь впервые используются per-image actual routes, сохранённые forward hook
на `model.router`, а не исторический mixed-stage агрегат history.
Supervision target определён только для positive examples:
PS→expert0, FLUX dev/fill→expert1. У clean target нет; их routing не считается
ошибкой классификации. Inference получает только RGB.

На1921 positives accuracy **1775/1921 =0.923997918**, ошибок146.
Матрица ниже: строки — исторический training-family target, столбцы —
predicted RGB expert. Числа не описывают выбор лучшего по Dice эксперта.

| Positive family target | Predicted expert0 | Predicted expert1 |
|---|---:|---:|
| PS→0 | 597 | 49 |
| FLUX→1 | 97 | 1178 |

По всем2353 rows router выбрал expert0 для964, expert1 для1389;
на edits —694/1227, на source-clean —270/162.

| Family | Rows | Wrong family route | Accuracy | Tiny rows | Tiny wrong route | Tiny accuracy |
|---|---:|---:|---:|---:|---:|---:|
| PS | 646 | 49 | 0.924149 | 180 | 38 | 0.788889 |
| FLUX dev | 648 | 74 | 0.885802 | 180 | 52 | 0.711111 |
| FLUX fill | 627 | 23 | 0.963317 | 178 | 20 | 0.887640 |

**110/146 ошибок family-route относятся к GT<1%**, хотя tiny составляют
538/1921 positives. Малые edits трудны одновременно для routing и сегментации;
эта корреляция не доказывает, что смена route исправит маску. Family-target
не является oracle лучшей головы. Постоянная head1 почти равна hard router
по AIC; tiny Dice у неё немного выше0.541772 против0.539400. Это результаты
разных одновременно выбранных thresholds, не изолированная causal ablation.

Calibrated policy меняет PS Dice0.748269→0.750188, FLUX dev
0.772045→0.771429, FLUX fill0.828632→0.828344. Tiny overall меняется лишь
0.539400→0.539845; крупного исправления локализации этот sweep не дал.

## Парный scene-bootstrap

Использованы1000 draws, `numpy.random.default_rng(42)`,156 лексикографически
отсортированных scene IDs, каждый draw —156 сцен с возвращением. Одна и та же
кратность сцены одновременно применяется к её positives/cleans и всем policies.
После resampling считаются row-macro Dice/FPR и их harmonic AIC; thresholds
и веса заморожены. Для каждой policy первые10 draws дополнительно сверены
с прямым взвешиванием всех2353 rows, ошибка≤1e-12.

| Frozen comparison | ΔAIC | Paired scene CI95 |
|---|---:|---:|
| Calibrated − RGB hard | +0.000216197 | [−0.000499410, +0.001137457] |
| Calibrated − probability mean | +0.000020400 | [−0.001366023, +0.001146687] |

Интервалы условны на уже выбранные weights/epochs/policies/gates.
Scalar policies выбирались из299 combinations, calibrated — из6877;
повторный выбор на том же holdout усиливает selection optimism. Bootstrap
не устраняет его, не моделирует новые clean domains, неизвестные генераторы
или training variance. Ноль наблюдавшихся alarms даёт вырожденный empirical
FPR bootstrap и не доказывает отсутствие риска на иных изображениях.

Точный private proof с hashes, всеми шестью metrics, subgroup counts/Dice,
route confusion и paired CI:
`artifacts/final-metrics/moe-posthoc-policy-audit.json`, SHA256
`16dbf3e816d99717bf718b56e7a011189ff5cf8cf19756d4671031ee028b8f6e`.
Одноразовый CPU script — `/private/tmp/slava_moe_posthoc_audit.py`.

[Comet завершённого posthoc](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/df089e4aa06b41beac40e6f97d7c5cac).
RGB/GT pixels, test features, `.env`, веса, внешние наблюдения и GPU для этого
аудита не читались; small metadata transfers использовали согласованный SSH.
Source, global registry и существующие submission/weights не изменялись.

## GT-oracle двух замороженных голов: предел исправления routing

Дополнительный CPU-аудит использует те же2353 native VAL rows и уже выбранные
пороги: head0=0.65, head1=0.35, общий class threshold0.99, min-area0,
`keep_small_masks=True`. Нового поиска порогов нет. Для каждого positive GT-oracle
выбирает большую из двух **gated Dice**; обе головы имеют0/432 alarms, поэтому
oracle FPR также0. Проверены source SHA256/bytes трёх NPZ и точный replay
head0/head1/RGB hard/calibrated; pixel data, веса и test не читались.

Получено **oracle Dice0.790023084, AIC0.882695973**. Даже недоступный на инференсе
идеальный выбор этих двух frozen head/gate policies остаётся ниже0.91; при FPR0
для0.91 нужен Dice0.834862385, на0.044839302 выше oracle. Против actual calibrated
AIC0.878208652 максимальный выигрыш такого oracle составляет лишь0.004487321.
Head0 лучше на833/1921 positives, head1 — на936, равенство — на152. Среди538
GT<1% oracle Dice0.554478 против0.541772 у head1; для180 PS tiny —0.449931.

Это **ограниченная диагностическая верхняя граница только для указанных frozen
голов и gates**, не предел для других порогов или дообучения. GT-oracle нельзя
использовать на инференсе или отправлять в систему. Тот же многократно
использованный VAL не является независимым holdout. Результат показывает, что
исправлением выбора между этими двумя готовыми policies цель0.91 не достигается;
нужно улучшать предсказания масок. Policies и готовый submission не менялись.

Private proof: `artifacts/final-metrics/moe-frozen-head-oracle-diagnostic.json`,
SHA256 `9cc03eda4836d6f9e72f27a0cea4a23873cb1abc76005710eececc7fedc4b486`.
Одноразовый CPU script: `/private/tmp/slava_moe_frozen_head_oracle.py`.
