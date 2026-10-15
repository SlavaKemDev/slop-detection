# A512 + native B256: synthetic compute feasibility

15 октября 2026 года. **Проверена только вычислительная возможность**, не
новая inference policy и не качество. Текущие A448/B384 six-epoch runs
продолжаются; до их завершения, audits и проверки бюджета новая геометрия
не выбирается. Production source, guards, crop, launcher и tests не менялись.

Причина рассмотреть запасной controlled trial — текущий разрешённый VAL:
у A448 warm после **первой** эпохи AIC около0.75625 и Dice GT<1% около0.317,
против parent576 около0.848927/0.522. Адаптация к другой геометрии ещё идёт;
это не результат завершённого A-run и тем более не оценка joint A+B.
Гипотеза: более крупный coarse input может помочь общей классификации и
локализации, оставляя меньше FLOPs для fine crop. Она ещё не проверена.

Ранее [train/VAL metadata EDA](fold_representativeness.md) дала median GT area
2.113%/2.323%, долю<1% —28.387%/28.006%. Это мотивирует изучение небольшого
native window, но **не доказывает**, что правка помещается в256×256:
она может быть вытянутой, разорванной или занимать несколько частей кадра.
По сравнению с384×384 площадь fine window уменьшается до44.44%, то есть
теряется55.56% его потенциального контекста; coarse probabilities вне окна
предполагалось бы сохранять. Выигрыш качества из этого не следует.

## Фактический CPU profile

Две новые модели `weights=None`, seed42, batch1 FP32 CPU, ровно **один
synthetic forward каждой** через существующий `aic.flops_check.strict_gflops`
и `torch.utils.flop_counter.FlopCounterMode`. Encoder
`tu-maxvit_tiny_tf_512.in1k`, UNet widths `(64,32,16,8,8)`, normalized encoder,
forensic fusion, single head; `img_size`512/256. Pretrained weights не читались
и не скачивались, download entrypoints заблокированы, HF offline.
RGB/GT/contest test, checkpoints, `.env`, сеть и GPU не использованы.

| Pass | Strict GFLOPs | Parameters | Mask / class output | Finite | CPU construction / profile |
|---|---:|---:|---|---|---:|
| A512 | 70.604018688 | 30 843 483 | 1×1×512×512 / 1×1 | да | .439 / .967 s |
| B256 | 15.675906048 | 30 719 835 | 1×1×256×256 / 1×1 | да | .409 / .182 s |
| Сумма | **86.279924736** | **61 563 318** | два forward | да | — |

Запас до100 GFLOPs — **13.720075264**, разница с измеренными
A448+B38489.227078464 — **−2.947153728 GFLOPs**.
Coarse512 получает на30.61% больше input pixels, чем448; это арифметика
геометрии, не измеренный прирост accuracy. CPU seconds здесь — длительность
профилирования, **не inference benchmark на H100**.

В стандартном registry посчитаны операции convolution/addmm/bmm:

| Pass | Convolution FLOPs | Addmm FLOPs | Bmm FLOPs |
|---|---:|---:|---:|
| A512 | 24 741 576 704 | 35 433 481 216 | 10 428 960 768 |
| B256 | 6 188 072 960 | 8 858 371 072 | 629 462 016 |

Каждый проход также наблюдал32 вида операций, отсутствующих в FLOP registry,
1991 вызов: среди них softmax, normalization, activation, elementwise
add/mul, interpolation, views/copies. Полные фактические call counts
сохранены в JSON, им не приписывались вымышленные FLOPs. Это ограничение
штатного счётчика, а не утверждение, что все операции модели подсчитаны.
Finite checks выполнены вне counter. Native resize, integral-window search,
paste/postprocess и передачи данных не профилировались. Native output-size
восстановление или качество joint policy здесь не проверялись.
**50 мс на H100 этим расчётом не подтверждены.**

## Что потребуется, только если вариант будет выбран позже

Сейчас implementation намеренно жёстко ограничивает другую геометрию.
Нельзя подставить512/256 в checkpoint args без согласованных изменений:

- `aic/model.py:init_roi_from_576`: exact targets448/384 и 22 known relative
  bias tables. Для512/256 понадобился бы отдельный bounded transfer35×35→
  31×31/15×15 с теми же strict finite/key/shape/parent provenance guards.
  Generic warm initializer не требуется ослаблять.
- `aic/roi.py`: новая явно отличимая fixed policy metadata, её architecture/
  bundle/training guards, frozen-A loader, forward sizes, selector window256,
  paste и FLOP metadata. Существующую v2 A448/B384 нельзя переименовать
  молча. Один A-classifier остаётся общим; третьего forward не предполагается.
- `aic/data.py`: train-only native crop сейчас384 с jitter±128, а config
  отвергает другие sizes. ДляB256 нужен согласованный aligned crop и tests
  focus/random/bounds/empty-label/VAL-no-crop; площадь GT не должна попадать
  в inference selector.
- `aic/train.py` и `scripts/train_final_native_roi.sh`: fixed A/B geometry,
  early/resume/provenance guards, saved policy и имена новых outputs.
  Существующие результаты нельзя перезаписывать или смешивать с новым run.
- `aic.predict`/`scripts/benchmark_final.py` и integration tests: согласованное
  восстановление нового frozen bundle, два точных forwards и native mask;
  benchmark сейчас явно считает448/384. Нужны обновлённые ROI-transfer,
  crop, bundle, trainer, launcher, inference/benchmark replay tests и уже
  затем actual runtime/format verification.

Это список зависимостей для возможного будущего controlled trial,
**не реализованный план обучения и не разрешение на дополнительные расходы**.
Ни модель/epochs/loss, ни split/thresholds текущих runs не изменены.

Proof: `artifacts/final-metrics/maxvit-trained-roi512-256-feasibility.json`;
одноразовый profiler — `/tmp/slava-trained-roi512-256-profile.py`.
Versions: Python3.12.13, Torch2.5.1, timm1.0.15, SMP0.5.0.
SHA256 прочитанного `aic/model.py`:
`01b7af1050fb81b53dbd8de9eb223bf4f7360ae08d097b5fe9ac877b408a2d38`.
