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
только по stage2 validation. Промежуточные числа не определяют итоговый выбор.

| Epoch | AIC | Dice positive | FPR clean | Mask threshold | Class threshold | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.45679 | 0.35406 | 0.35648 | 0.70 | 0.00 | 390 |
| 5 | 0.70010 | 0.58143 | 0.12037 | — | — | — |

Первый Dice: PS 0.41064, FLUX dev 0.34349, FLUX fill 0.30668.
По площадям stage2 GT: <1% 0.13221, 1–5% 0.41608, ≥5% 0.48925.
FPR official-stage1 negatives 0.42578. К пятой эпохе Dice для правок <1%
вырос до 0.31955; они остаются трудной подгруппой. Полные значения epoch5:
AIC `0.7001019149824812`, Dice positive `0.5814342802858441`, FPR clean
`0.12037037037037036`, Dice <1% `0.31954567933911765`. Пороги и длительность
этой эпохи в данную запись не переносились; прочерки не означают нулевые значения.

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
общих storage и преобразования dtype. Уже запущенный baseline использует
прежний код до конца, его состояние не меняется.

Два PS/stage1 и FLUX experts используют общий encoder и clean/fake classifier;
RGB router выбирает один decoder. Запуск следует после single-head на том же
manifest, sampler/seed и аугментациях. Результатов MoE пока нет.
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

Всё обучение и полные архивы находятся на Vast; локально только bounded EDA,
smoke и таблицы статистик. Основной RTX4090 — $0.701389/h с 150 GB диска,
остановленный диск — $0.034722/h. Несколько дешёвых объявлений не удалось
арендовать; обновлённый MCP для последней попытки сообщил no_such_ask.
Второй инстанс не создан. Лимит всех расходов $20; итоговая стоимость и
выбор checkpoints будут записаны после завершения сравнения.
