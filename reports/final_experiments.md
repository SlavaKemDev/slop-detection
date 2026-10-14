# Финальные эксперименты: slava-stage2-eda-moe

Статус на 15 октября 2026: обучение первого сравнения продолжается.
Метрики ниже получены на выделенной stage2 train-validation, не на leaderboard.
Comet project: `aiijc26-slava-stage2-eda-moe`.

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
только по stage2 validation. Числа первой эпохи — ранний ориентир.

| Epoch | AIC | Dice positive | FPR clean | Mask threshold | Class threshold | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.45679 | 0.35406 | 0.35648 | 0.70 | 0.00 | 390 |

Первый Dice: PS 0.41064, FLUX dev 0.34349, FLUX fill 0.30668.
По площадям stage2 GT: <1% 0.13221, 1–5% 0.41608, ≥5% 0.48925.
FPR official-stage1 negatives 0.42578. Крошечные правки — основной ранний
провал; делать окончательный выбор архитектуры по первой эпохе рано.

## MoE и аппаратная проверка

Профиль single-head показал около 74 ms/step на последовательную EMA при
~69 ms forward и ~48 ms backward. FP32 EMA переведена на групповые
`foreach_mul_` → `foreach_add_` и копирование integer buffers; порядок арифметики
сохранён. Для низкой точности, несовпадающих dtype и общих floating storage
остаётся старый путь. CPU-проверка 50 меняющихся обновлений с BN/SRM/counters
побитно совпала; перед MoE отдельно требуется такая же проверка CUDA. Уже
запущенный baseline использует прежний код до конца, его состояние не меняется.

Два PS/stage1 и FLUX experts используют общий encoder и clean/fake classifier;
RGB router выбирает один decoder. Запуск следует после single-head на том же
manifest, sampler/seed и аугментациях. Результатов MoE пока нет.
Strict B4@768 model forward с одним выбранным decoder — 84.015902 GFLOPs.
Полный путь до PNG на H100 80 GB пока не измерен. Для воспроизводимого замера
подготовлен scripts/benchmark_final.py; он использует только stage2 validation,
точные EMA/precision/layout/thresholds checkpoint и логирует результат в Comet.

## Расходы и источники

Всё обучение и полные архивы находятся на Vast; локально только bounded EDA,
smoke и таблицы статистик. Основной RTX4090 — $0.701389/h с 150 GB диска,
остановленный диск — $0.034722/h. Несколько дешёвых объявлений не удалось
арендовать; обновлённый MCP для последней попытки сообщил no_such_ask.
Второй инстанс не создан. Лимит всех расходов $20; итоговая стоимость и
выбор checkpoints будут записаны после завершения сравнения.
