# MaxViT576: shared forensic fusion и два routed decoder

Завершённый 6/6 warm-run от того же завершённого 16-epoch
`maxvit-576-fusion-posdice/best.pth` EMA, что и single-head warm-control.
Raw best/last EMA6: native AIC0.8519618779624286. Frozen small-mask policy:
**AIC0.8779924549775528**, Dice0.782519207533482, FPR0/432,
gates0.5/0.99/0. Веса/ZIP скачаны и проверены;
[точный реестр](final_experiments.md), [воспроизведение](reproduce_stage2.md).
Это VAL, переноса на конкурсный test пока не подтверждает. Переносятся веса из
разрешённых train stage1/stage2; веса исторических stage1-экспериментов
для инициализации не используются.

Модель принимает только RGB. У неё общие MaxViT-T encoder, classification
head, RGB-router и forensic-ветка SRM/Bayar→project→resize→mix.
Forensic получает восстановленный raw RGB до преобразования нормализации
encoder. В новой ветке `forensic_fusion=True, num_experts=2` forensic и mix
считаются один раз на полном batch, независимо от распределения маршрутов.
Общий residual добавляется к feature выбранного decoder перед его
segmentation head. Decoder/head независимы; на одном изображении работает
одна пара. Forensic BN видит весь batch один раз, не подмножества семей.

Действующий frozen ZIP использует hard routing. Отдельно подготовлена
[posthoc mean-policy](maxvit_moe_posthoc_recipe.md) с флагом `mean_experts=True`;
её качество ещё не оценено. Existing `expert_index` задаёт маршруты
только для train; обычный inference выбирает `argmax(router(RGB))`.
Train metadata задаёт expert0 для PS/stage1, expert1 для FLUX; clean получают
маршрут в процессе обучения. Это два семейства преобразований, не два этапа.
`return_router=True` сохраняет прежний интерфейс. Старые пути
`forensic_fusion=False` и single-head fusion сохраняют прежние операции и
state keys. Fusion по-прежнему требует UNet и включённую forensic-ветку;
поддерживаются только один или два эксперта.

Штатный `init_experts_from_single` загружает shared encoder/classifier/
forensic/mix из EMA parent и копирует parent decoder/head в обе независимые
пары. Router остаётся свежим. На старте оба forced head и RGB routing
воспроизводят parent prediction; штатный trainer дополнительно проверит
zero-step native VAL на сохранённых parent gates перед обучением.
`convert_expert_state`/posthoc export отдельной головы сохраняет shared
forensic и mix, удаляя только router и лишний decoder/head.

## Контроль эксперимента

Планируемый run `maxvit-576-fusion-posdice-warm-moe` использует тот же режим,
что и `maxvit-576-fusion-posdice-warm-control`: 6×16000 sampled rows,
batch8/workers6, seed42, LR3e-5 всех параметров, encoder LR scale1,
EMA0.99, stage2 fraction0.75, negative fraction0.3, base stage1/lightfreq
stage2, input576 и decoder widths `(64,32,16,8,8)`, encoder normalization
и forensic fusion. `positive_only_dice=True`, `v5_core_loss=False`.

Существующее обучение MoE принудительно направляет известные train-семейства
PS/stage1 и FLUX в разные головы; clean с неизвестным семейством посещают
обе. Router CE с прежним коэффициентом0.2 обучается только по известным
train-семействам. Это сравнение архитектуры вместе с имеющейся family-router
supervision, а не чистая проверка числа decoder без дополнительной цели.
Классификация остаётся общей. На VAL/test GT family как маршрут не подаётся.

Frozen manifest SHA256:
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
Порог, checkpoint и выбор модели — только по прежней stage2 VAL;
повторное сравнение на том же holdout сохраняет selection optimism.
Различие train-подмножеств позволяет головам получать разные градиенты,
но не гарантирует полезную специализацию или рост независимого качества.

## Измеренная вычислительная стоимость

15 октября 2026 выполнены два реальных CPU forward для **реального**
MaxViT576 fusion2, batch1, FP32, `encoder_weights=None`, HF offline.
Входы синтетические, реальные изображения и веса не скачивались.
Использован existing `scripts.benchmark_final.SelectedExpert` с каждым
маршрутом и `aic.flops_check.strict_gflops`, то есть
`torch.utils.flop_counter.FlopCounterMode`.

| Forced route | Строгие GFLOPs | Encoder / forensic / mix | Decoder0 / decoder1 | Результаты |
|---|---:|---|---|---|
| 0 | **93.005327936** | 1 / 1 / 1 | 1 / 0 | finite mask1×1×576×576, cls1×1 |
| 1 | **93.005327936** | 1 / 1 / 1 | 0 / 1 | finite mask1×1×576×576, cls1×1 |

Router включён в оба измерения. Всего хранятся **31,456,806** параметров,
но второй decoder/head в GFLOPs одного выбранного маршрута не исполняется.
Ignored evidence:
`artifacts/final-metrics/maxvit-fusion-moe-resolution576-profile.json`.
SHA256 измеренного `aic/model.py`:
`85f7bb36fdd5ebe97bef11788b7a03e9f88f64a08afe078867e9598c60bfac2f`.
Среда профиля: Python3.12.13, torch2.5.1, timm1.0.15, SMP0.5.0.
Число меньше 100 GFLOPs; оно не подтверждает ограничение 50мс на H100.
H100 latency не измерялась.

Локальные tiny-тесты проверяют EMA preference, независимость storage голов
и parent, оба forced route/mixed/RGB replay в FP32 и CPU BF16, один shared
forensic/encoder/mix вызов, один forensic BN update на batch, конечные
разные градиенты routed heads, отсутствие выполнения невыбранной головы,
строгую загрузку state и export каждой головы в single-fusion модель.
Отдельно проверяется точное сохранение старых forward и state keys.

## CPU feasibility: обе головы с одним encoder, пока без inference policy

15 октября отдельно проверена вычислимость двух decoder/head на общих
features MaxViT576. Это первоначальный **исследовательский профиль** до
реализации mean-policy; действующий frozen ZIP исполняет один выбранный
маршрут. Позднее подготовлена opt-in реализация и отдельный профиль полного
forward97.448472128GF, описанные в [posthoc-рецепте](maxvit_moe_posthoc_recipe.md).
Качество этой смеси ещё не измерено и улучшение не заявляется.

Один synthetic CPU FP32 forward реальной модели `weights=None` через
`strict_gflops(SelectedExpert(model,0),576)` дал **93.005327936 GFLOPs**.
Hooks подтвердили ровно один вызов encoder, classifier, router, forensic,
mix, decoder0 и head0. На сохранённых encoder features и общем forensic
residual затем исполнены существующие второй decoder и segmentation head:

| Компонент | GFLOPs |
|---|---:|
| Дополнительный decoder | 4.395368448 |
| Дополнительный segmentation head | 0.047775744 |
| Второй decoder/head суммарно | **4.443144192** |
| Полный forced forward + дополнительная пара | **97.448472128** |

Общая часть в этой декомпозиции — 88.562183744 GFLOPs. Чтобы консервативно
учесть elementwise операции, не учитываемые штатным counter, вручную
прибавлены оба residual additions: `2 × 1 × 8 × 576²` =0.005308416 GFLOPs,
и арифметика смеси probabilities: два умножения и одно сложение на пиксель,
0.000995328 GFLOPs. Получается **97.454775872 GFLOPs**, запас
**2.545224128 GFLOPs** до100. Дополнительная маска1×1×576×576 конечна.

Это оценка model operations по `FlopCounterMode` с указанными ручными
добавками; sigmoid, native preprocessing/postprocessing и полная latency
не измерены. **50 ms на H100 не подтверждены.** Если policy будет разрешена,
она должна повторно использовать features; два полных model forward сюда
не укладываются. Головы обучаются разным семействам, поэтому усреднение
может ухудшить верный expert или FPR; его пороги потребуют отдельной проверки
только на фиксированной VAL. Существующий подход weight soup дешевле по
инференсу с одной головой, но усреднение весов не эквивалентно усреднению
предсказаний.

Ignored evidence:
`artifacts/final-metrics/maxvit-fusion-moe-dual-head576-profile.json`.
SHA256 профилированного `aic/model.py`:
`01b7af1050fb81b53dbd8de9eb223bf4f7360ae08d097b5fe9ac877b408a2d38`.
Профиль выполнялся только локально на synthetic input, без pretrained
downloads, реальных checkpoint weights/изображений, GPU или изменений приложения.
