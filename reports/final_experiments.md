# Финальные эксперименты: slava-stage2-eda-moe

Статус на 15 октября 2026: baseline завершил 10/10 эпох, warm-single — 6/6;
warm-MoE продолжает run из 6 эпох, получены epoch1–3. MaxViT@512 подготовлен
для следующего запуска, но ещё не обучался. Итоговое сравнение не завершено.
Метрики ниже получены на выделенной stage2 train-validation, не на leaderboard.
Comet project: `aiijc26-slava-stage2-eda-moe`.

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
общих storage и преобразования dtype. Уже запущенный baseline использует
прежний код до конца, его состояние не меняется.

Два PS/stage1 и FLUX experts используют общий encoder и clean/fake classifier;
RGB router выбирает один decoder. Запуск следует после single-head на том же
manifest, sampler/seed и аугментациях. [Comet MoE](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/37149ce9150843969c759c482759d558). Результаты будут добавлены после обучения.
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
реальное дообучение ещё не запускалось; теперь warm-single завершён, warm-MoE
обучается.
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

### Warm-MoE: обучение ещё продолжается

Две головы инициализированы тем же baseline EMA; initial native AIC
≈0.71336753. Из запланированных 6 эпох сейчас получены AIC epoch1 ≈0.400557,
epoch2 ≈0.399690, epoch3 **0.7131087429660858**. Router accuracy около 0.84
на positives двух этапов — не доказательство качества локализации и не
stage2-only метрика. Улучшение epoch3 не делает незавершённый run победителем.
Наблюдения по ранним эпохам и границы причинных выводов вынесены в
[отдельный warm-MoE diagnostic](warm_moe_diagnostic.md); здесь его не подменяем.

### Следующий подготовленный контроль: MaxViT@512

После cold-MoE resume запланирован `scripts/train_final_maxvit.sh`;
**MaxViT@512 ещё не обучен**. Рецепт использует `tu-maxvit_tiny_tf_512.in1k`,
ImageNet initialization и `--encoder-normalization`, добавленный в commit
`c4ba2b5`. Dataset сохраняет legacy ImageNet mean/std, а внутри модели перед
forensic stem применяется аффинное преобразование к ожидаемым TF mean/std
`(0.5, 0.5, 0.5)` / `(0.5, 0.5, 0.5)`. Флаг сохраняется в checkpoint args и
восстанавливается predict/eval/benchmark; warm/resume с несовместимым флагом
отвергается. Метаданные preprocessing берутся из локального registry.

Для старых B4 checkpoint отсутствие флага означает `False`: дополнительного
преобразования нет, state keys сохранены. CPU-регрессия на загруженном
warm-single best при размере32 подтвердила побитно прежнее поведение B4.
Эта проверка не подтверждает точность ещё не обученного MaxViT или H100 latency.

Присланные образцы submission содержат 1 890 строк img_path/prediction_path;
формат соответствует predictions/<stem>_pred.png и текущему aic.predict. Прочитаны
только CSV и оглавление ZIP, маски образца не использовались для выбора модели.
SHA256 template CSV: 57582352ae66652181202a5a8f7b2791e4e9868927c66adc49b7af8def4d75d7.
После freeze весов/порогов полный stage2 test проходит финальный inference,
валидируется и готовый ZIP скачивается на Mac. Test-данные на Mac не скачиваются.

Дорогой H100 не арендован по пожеланию пользователя. SSH к hse-hpc не ответил;
H100 80 GB deadline остаётся неподтверждённым. Для следующего обучения найден
RTX4090 около $0.4833/h с 60 GB; перенос подготовленных 19 GB оценивается в
$0.124 трафика. Это предложение ещё не арендовано. Основной сервер продолжает
исходные pilots, чтобы не менять ход эксперимента; лимит общих расходов $20.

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

После пилота сравниваем контроль single-head warm и MoE warm от одной
**baseline EMA epoch8**,6×12000,LR5e-5, одинаковые split/seed/аугментации.
Отдельный warm single-control меняет только баланс official/source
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
