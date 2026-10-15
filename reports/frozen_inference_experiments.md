# Frozen inference: warm single, 832 и фиксированный ROI

Состояние на 15 октября 2026, 11:02 UTC: warm threshold-tail, resolution832 и ROI завершены; их ZIP, метаданные и VAL NPZ сохранены локально. Лучший из этих результатов на выделенной VAL — resolution832, AIC **0.731650429792479**. Это оценка на используемом для выбора политик holdout, а не результат конкурсного test.

Все три эксперимента используют одну EMA-модель `b4-768-single-warm/best.pth`, родительскую эпоху 5, SHA256 `ab79781587ba17e1d55f567ba89a2221163076a9d7e71dffdbbb18593dda035a`. Нового обучения нет; поле `epoch=5` в экспортах обозначает родительский checkpoint. Экспорт сохраняет выбранные EMA-веса в `model`, `ema=None`; инференс воспроизводит сохранённые веса и пороги.

Общий prepared-index SHA256: `2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`. Objective включает только stage2 VAL: 2353 строки (1921 edit, 432 clean), 156 групп сцен. `group`, `img_path` и `label` всех трёх NPZ побитово совпадают; физические clean-копии не являются 432 независимыми сценами.

| Политика | VAL AIC | Dice positive | FPR clean | Mask / cls / min-area |
|---|---:|---:|---:|---|
| Warm 768, threshold-tail | 0.7254006577463293 | 0.604209084218689 | 0.09259259259259259 | 0.95 / 0 / 0 |
| Warm 832 | **0.731650429792479** | 0.6150615480570234 | 0.09722222222222222 | 0.975 / 0 / 0 |
| Warm ROI 448→640 | 0.6947031426557208 | 0.574024664877643 | 0.12037037037037036 | 0.85 / 0 / 0 |

Threshold-tail перебрал mask `[0.95, 0.975, 0.99, 0.995, 0.999]`, 13 прежних class-порогов, min-area=0. Родительский порог 0.95 остался лучшим; same-pass replay delta AIC равна 0. [Comet threshold-tail](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/cda0084416c74154940d334a35c05ed4).

832 использует один forward родительской модели при увеличенном входе, без дообучения. При родительских порогах 0.95/0/0 AIC=0.7312234111699053, Dice=0.640520966547878, FPR=0.14814814814814814. Выбор 0.975 на VAL добавляет 0.0004270186225736605 AIC; итоговая разница против сохранённого warm768 составляет +0.0062497720461496264. Сравнение 768/832 относится к разным forward. Строгий подсчёт модели: 98.600911424 GFLOPs; время на H100 не измерено. [Comet resolution832](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/7cde7a56cd63473297457da667212df0).

ROI — одна заранее заданная RGB-политика: coarse full-image 448, окно максимальной суммы coarse-probability размером min(640,H)×min(640,W) в исходных координатах, один crop-forward 640 и замена probability внутри окна. Снаружи остаётся coarse; class-score берётся только из coarse. GT, выбранный threshold и исходник до редактирования не участвуют в выборе окна. Третьего 768-forward нет. При родительских порогах AIC=0.6768359621372757; после VAL-подбора 0.85 итог остаётся ниже родителя на 0.030697515090608585. Суммарно два forward дают 86.939138176 GFLOPs; время на H100 не измерено. [Comet ROI](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/77bf940667e246abbcc95f9170ac1c19).

832 и ROI перебрали 23 mask-порога (0.05…0.95 с шагом 0.05, затем 0.975/0.99/0.995/0.999), 13 class-порогов, min-area=0: 299 комбинаций каждый. Расширение поиска и сравнение нескольких политик на одном holdout добавляют оптимизм отбора; небольшой положительный delta не доказывает улучшение на независимых данных. Пороги и выбор политик не используют test-сигнал. Scene-bootstrap выполняется отдельно по сохранённым VAL NPZ.

## Сохранённые артефакты и воспроизводимость

Локальные каталоги: `artifacts/experiments/<run-name>/`, где имена соответствуют `b4-768-single-warm-threshold-tail`, `b4-768-single-warm-resolution832`, `b4-768-single-warm-roi448-640`. Для каждой политики сохранены `best.json`, `summary.json`, `comet.json`, `split.json`, `validation_stats.npz`, один финальный ZIP и его два JSON sidecar. `source_artifact_hashes.json` и `local_archive_verification.json` фиксируют source/local SHA и проверки. Веса скачаны только для нового VAL-лидера832; повторные веса warm-tail и худшие ROI-веса не скачивались.

| Артефакт | SHA256 |
|---|---|
| Warm-tail VAL NPZ | `bb661ba0e27fa024edddb505dc8355cf1b56288df4736849b6162d12438095b9` |
| Warm-tail ZIP | `114a2f21ea2f65f55c984e5929d3269c7c7641c9f5914e677e3b0070256b22fb` |
| Warm-tail source validation JSON | `ef968b328a865818a501dafc1a4099ea9f1fba8d8b9586018689cb4c05468e15` |
| 832 VAL NPZ | `5f556fd887a7d50fbc2e49d7b5059768bfa9b30b164ca84a1719dd5527f19344` |
| 832 ZIP | `fb7cf284ecacc02eb7eb0bdfbed30de43447efa3fd0a94f3f4a9ae1074d82465` |
| 832 source validation JSON | `04414def06157cf24372e946c8bd9f17a3b34032595884aa9c2f67ff7e77e304` |
| 832 frozen best.pth, 81,658,642 bytes | `35461b62d8d6ff58ae700e623eae86cf85ac6f53ebcc5da2c829fe065966c301` |
| ROI VAL NPZ | `5c226a926d747cd0751e09abb85945b8f69e4089381e964d9fe4fb97aacefa17` |
| ROI ZIP | `5c9366bea8a05a27c41a3625f69036adc82b0d4aae05631147a0eeb517bbf529` |
| ROI source validation JSON | `7e46ae4e48ac67070e85bb8232298fb5cfd30886bc3c3cece075b4716fea20f0` |

Все три скачанных ZIP согласованы по SHA с серверной валидацией и Comet; локально проверены точное покрытие и порядок 1890 строк `test.csv`, отдельные PNG mode L, значения только 0/255, отсутствие лишних файлов и размеры каждой маски. Сервер сверил native-размеры с RGB; локальная проверка без скачивания test RGB сверила геометрию с уже проверенным baseline ZIP. Поэтому исходный локальный валидатор честно хранит `native_sizes_verified=false`, а отдельные evidence-поля — server-native PASS и совпадение размеров baseline. Test CSV SHA256: `1f0881f0141a978b49edcf03c7c9621637982bda5e4ef3f28952f3bad546d1a1`.

Все три ZIP произведены кодом `bfc8807ad017ba4c651a6ee51564433314483b23`, BF16 AMP, NHWC, batch=1. Дополнительно warm-tail сравнен с ранее сохранённым warm-single ZIP: `submission.csv` совпадает байт в байт, все 1890 декодированных PNG-массивов идентичны. Изменение PNG-compression и timestamp может менять байты ZIP при тех же масках; побитовая идентичность ZIP между разными GPU/backend не обещается. Маски test проверялись только на формат, размеры и воспроизведение уже замороженного результата; их статистики не использовались для выбора модели или порогов.
