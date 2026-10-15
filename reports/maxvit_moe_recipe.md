# MaxViT576: shared forensic fusion и два routed decoder

Это новая warm-гипотеза от того же завершённого 16-epoch
`maxvit-576-fusion-posdice/best.pth` EMA, что и single-head warm-control.
Результатов обучения этого MoE пока нет. Переносятся текущие веса из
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

Новых flags и dense-forward API нет. Existing `expert_index` задаёт маршруты
только для train; обычный inference выбирает `argmax(router(RGB))`.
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
