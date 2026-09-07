# slava-moe-v6

Hard-routed image-level Mixture of Experts для локализации сгенерированных
областей. Ветка наследует лучший pipeline `tiom4eg-v5-combined`, но обучает все
три компонента заново: старые веса несовместимы с уменьшёнными экспертами и
отдельным router.

## Архитектура

```text
native image -> RGB 576 -> router 352
                            |-- clean   -> empty mask
                            |-- subtle  -> subtle MaxViT expert
                            `-- obvious -> obvious MaxViT expert
```

Router выдаёт три класса. Для любого изображения запускается не более одного
эксперта. `subtle` специализируется на небольших/слабых правках, `obvious` — на
крупных. Между их train-диапазонами оставлено перекрытие 4–12%, чтобы ошибка
router около рабочей границы 8% не была катастрофической. Все negative входят в
обучение обоих экспертов.

Native-изображения и augmentation canvas остаются 1024×1024, как в лучшем v5.
Tensor MaxViT и forensic view имеют размер 576×576; router уменьшает этот же RGB
до 352×352 внутри своего `forward`, поэтому train и submission пути совпадают.

## Строгий бюджет

Замер `torch.utils.flop_counter.FlopCounterMode` в `.venv`:

| Компонент/маршрут | strict GFLOPs |
|---|---:|
| Router | 5.001294336 |
| Subtle expert | 92.706726464 |
| Obvious expert | 92.706726464 |
| Clean route | 5.001294336 |
| Router + subtle | 97.708020800 |
| Router + obvious | 97.708020800 |

Внутренний потолок — 98 GFLOPs, конкурсный — 100 GFLOPs. Фактический запас
тяжёлого маршрута равен 2.2919792 GFLOPs. Средние FLOPs по clean-изображениям не
используются для оправдания бюджета: оба expert route обязаны проходить отдельно.

Проверка:

```bash
.venv/bin/python -m aic.moe_flops --json
```

## Структура

- `aic/moe.py` — router, hard routing и сборка двух экспертов;
- `aic/train_router.py` — независимое обучение router;
- `aic/train.py` — обучение одного `subtle` или `obvious` эксперта;
- `aic/eval_moe.py` — validation полного реально исполняемого маршрута;
- `aic/predict_moe.py` — submission inference;
- `aic/moe_flops.py` — fail-fast resource gate;
- `configs/moe_v6.yaml` — единый зафиксированный контракт;
- `scripts/` — короткие команды для HSE-кластера.

## Порядок запуска

Сначала fail-fast проверка бюджета:

```bash
scripts/check_moe_budget.sh
```

После этого три независимых обучения можно запускать параллельно:

```bash
scripts/train_router.sh
scripts/train_expert.sh subtle
scripts/train_expert.sh obvious
```

Затем полный validation и submission:

```bash
scripts/eval_moe.sh
TEST_DATA=/path/to/test TEST_CSV=/path/to/test.csv scripts/predict_moe.sh
```

Ни обучение, ни скачивание данных автоматически не запускаются при импорте или
resource check. Конкурсный test читается только `predict_moe.py`.

## Текущий статус

Код и FLOPs-contract реализованы, но модели в этой ветке ещё не обучены. Поэтому
ветке не приписывается validation или leaderboard score до фактического cluster
run. Проверка latency на H100 также обязательна отдельно; CPU FLOPs smoke не
является доказательством соблюдения лимита 50 ms.
