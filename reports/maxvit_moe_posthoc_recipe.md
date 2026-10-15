# Fixed posthoc policies of the completed MaxViT MoE2

Подготовлена opt-in ветка существующего `scripts/evaluate_final_experts.py`:
`--keep-small-masks`. Это только локальный код и synthetic smoke;
**реальная GPU-оценка этих шести policies ещё не запускалась**.
Нового обучения или alpha-grid нет. Добавлена одна фиксированная
inference-only probability-mean policy с shared encoder.

Вход — original completed six-epoch MaxViT576 MoE2 best EMA:
`tu-maxvit_tiny_tf_512.in1k`, normalized encoder, forensic fusion,
UNet widths `(64,32,16,8,8)`, positive-only Dice без v5-core, channels-last
и BF16. Общий frozen manifest
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`;
только все2353 native stage2 VAL rows. Adjacent history обязана содержать
эпохи1..6, checkpoint — фактический best полной истории.
`validate_parent(...allow_advanced=True)` вызывается локальным import для
исключения circular import. Дополнительный guard отвергает ROI, posthoc,
keep-small parents, другую геометрию/ширины, отсутствие EMA и неполный run.
Полный запуск разрешён только на согласованном CUDA-сервере после root
review/commit/push и прохождения source guard текущей очереди.

Первый проход `rgb_hard` **до любого tuning** обязан воспроизвести original
saved mask/class/min-area policy и AIC с погрешностью≤0.002.
Reference считается с legacy class gate, независимо от включённого нового
флага. При несовпадении оценка останавливается; остальные модели и пороги
не перебираются. Исходные reference metrics/gates сохраняются в comparison.

## Шесть policies, пять inference passes по VAL

- `rgb_hard`: прежний RGB router и один выбранный expert; общий mask threshold.
- `head0` и `head1`: удалён router, сохранены shared encoder/classifier/
  forensic branch и выбранные decoder/head; по одному проходу каждой.
- `soup05`: фиксированное среднее весов двух decoder/head, shared tensors
  сохранены, integer buffers от head0. Это один decoder, не среднее output.
- `probmean05`: encoder/classifier/router/forensic/mix вычисляются один раз,
  затем оба decoder/head по одному разу. Фиксированное среднее0.5 их sigmoid
  probabilities в FP32 возвращается как finite clamped logit, чтобы сохранить
  существующий native-resize/threshold контракт. Фиксирована цепочка
  `probmean → clamp[FP32 eps,1-eps] → logit → общий sigmoid`;
  это не побитное тождество raw probability mean из-за clamp/rounding порядка
  1e-7. VAL и deployment повторяют одну и ту же цепочку. Это не два полных forwards.
- `rgb_calibrated`: исходный RGB router с отдельными mask thresholds для
  его двух predicted routes; повторного CNN-прохода нет, используются
  сохранённые `rgb_hard` Dice/area/cls и RGB routes. GT/source не выбирают route.

У пяти scalar policies общая фиксированная сетка **23 mask ×13 class ×1
min-area0 =299**. Mask grid0.05..0.95 шаг0.05 плюс .975/.99/.995/.999;
class grid0/.1/.2/.3/.4/.5/.6/.7/.8/.9/.95/.98/.99.
`rgb_calibrated` перебирает **23²=529 mask pairs ×13 class =6877 policies**,
тот же общий class/min-area gate. `keep_small_masks=True` передаётся обоим
штатным threshold helpers: class gate не подавляет candidate masks строго
меньше1%, min-area остаётся отдельным ограничением.

Выбор из6877 policies усиливает риск **selection optimism** по сравнению
с scalar grid; checkpoint/architecture также ранее выбирались на этом VAL.
Это не новый independent holdout. Не следует объявлять улучшение устойчивым
по малой разнице best AIC; нужны парные scene-level диагностики по сохранённым
статистикам. Эксперимент проверяет, помогают ли shared-head removal, fixed
weight soup или calibration router-specific thresholds на данном fold;
качество ни одной новой policy заранее не гарантировано.

## Артефакты и deployment

Для пяти CNN passes сохраняются pickle-free
`{policy}_validation_stats.npz`: raw threshold Dice/area/class/labels,
native img_path/group/source/kind/GT-area; у `rgb_hard` ещё RGB routes.
`comparison.json` содержит все шесть результатов, reference, source EMA,
SHA256 checkpoint, frozen manifest и победителя.

По умолчанию opt-in экспортирует **одного победителя** в root `best.pth`
с полным inference state, `ema=None`, фактическими выбранными gates и
saved `keep_small_masks=True`. У calibrated winner сохраняются обе
`threshold_expert0/1`; `aic.predict` и benchmark уже понимают эти gates.
Epoch — anchor исходного trained parent; optimizer/history нового обучения
не создаются. Рядом best/summary/comet/split JSON, вывод полностью пригоден
для штатного submission helper. Один best ZIP возможен только после
завершённой разрешённой GPU-оценки, без использования test для выбора policy.
Отдельные ZIP каждой policy не требуются. Существующий `--export-all` остаётся отдельной опцией
экспорта шести frozen checkpoints, автоматического test inference в evaluator нет.

Comet project `aiijc26-slava-stage2-eda-moe`, run
`maxvit-moe-small-mask-posthoc`; auth только из inherited server environment,
автоматические env/host/GPU/CPU/git/code/console logs выключены. Существующие
outputs сохраняются, opt-in требует свежую папку и не принимает внешний
`--baseline-result`, для которого нет parent weights в этом evaluator.

`mean_experts=True` сохраняется только для `probmean05`; это строгий bool,
разрешённый только для двух forensic-fusion UNet heads без ROI и без пары
expert thresholds. Forward требует eval mode и отвергает forced routes.
Training/resume и training diagnostic из dense checkpoint запрещены; CLI
для обучения такой модели нет. Предыдущий defaultFalse не меняет state keys
или outputs. Predict, benchmark и общий frozen builder восстанавливают flag;
benchmark считает весь dense forward один раз, без SelectedExpert.

Пять прежних policies выполняют shared encoder/forensic/classifier и один
decoder/head: около93 GFLOPs (single93.005325888, routed93.005327936).
Для нового **probmean05** выполнен один actual synthetic CPU strict forward
MaxViT576 `weights=None`, seed42, FP32, offline: **97.448472128 GFLOPs**,
31 456 806 parameters, finite mask1×1×576×576/class1×1. Hooks подтвердили
encoder/classifier/router/forensic/mix и оба decoder/head ровно по одному
вызову. CPU profile не является H100 latency. JSON с actual registry counts
и unregistered operator calls:
`artifacts/final-metrics/maxvit-moe-probmean576-profile.json`.
Счётчик не назначает FLOPs sigmoid/logit/elementwise/norm/view и прочим
unregistered ops; прежняя оценка97.4548 отдельно учитывала часть
elementwise отдельно. Native resize/postprocess и **50 мс на H100**
не подтверждены. Качество fixed mean и риск ошибок router остаются гипотезой;
обе головы могут ошибаться согласованно, среднее не гарантирует улучшения.

Без `--keep-small-masks` прежний evaluator сохраняет прежний grid/min-area,
legacy gates, winner.pth и export-all contract. CPU fixtures проверяют
default и новые gates на binary masks с boundary1%, replay abort до tuning,
пять passes, RGB-only route cache и predict-compatible winner export.
Реальные weights/dataset/GT/test, GPU, `.env`, сеть и сервер при подготовке
не использовались. Source остаётся локальным до отдельного решения root.
