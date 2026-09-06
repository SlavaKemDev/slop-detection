# Рекомендации для следующей итерации

Текущая точка отсчёта — AIC `0.952126`, Dice positive `0.910714`, official FPR
`0.002516`. Ниже перечислены отдельные будущие эксперименты; они не являются
частью уже полученного результата.

## 1. Усилить малые маски

Главный приоритет — группы `<1%` и `1–3%`, где Dice равен `0.569` и `0.686`.
Стоит проверить sampling/boost по площади маски, crop policy с сохранением малой
области и больший вес boundary/auxiliary supervision именно для малых объектов.
Каждый вариант нужно сравнивать на неизменном group split и отдельно следить за
official FPR.

## 2. Калибровать два порога совместно

Pixel и classification thresholds взаимодействуют. Подбирать их следует общей
сеткой по AIC, а не по Dice, сохраняя также устойчивость выбора на bootstrap или
нескольких validation folds. FPR считается всего по 795 official negative,
поэтому единичные ошибки заметно двигают результат.

## 3. Проверить несколько seed

Повторить короткое continuation с разными sampler seeds при фиксированном split.
Если checkpoints дают независимые ошибки, проверить weight soup или усреднение
EMA. Inference-ensemble почти наверняка нарушит текущий FLOP budget, поэтому для
финала предпочтительнее один объединённый checkpoint.

## 4. Делать узкие абляции

Отдельно проверить:

- SRM-only против SRM+Bayar;
- edge/auxiliary weights;
- negative-area target и weight;
- `small_boost` и mask-area-aware sampler;
- mild frequency augmentation без изменения inference graph.

Одна переменная на эксперимент позволит отличить настоящий эффект от дрейфа
sampler или threshold calibration.

## 5. Закрыть deployment gate

Текущий preflight честно сообщает, что exact `np.partition` deploy-cap validation
не реализован. Нужен отдельный end-to-end benchmark на целевой H100: decode,
resize, H2D/D2H, forward, sigmoid, postprocessing и PNG. Запас по строгим FLOPs
всего `1.37 GFLOPs`, поэтому расширять inference-модель без нового измерения
нельзя.

## 6. Сделать переносимый launcher

Immutable HSE bundle намеренно фиксирует абсолютные пути. Для экспертной
репликации стоит добавить отдельный portable wrapper с аргументом workspace и
явными путями к данным/checkpoint, не меняя аудируемый launcher и его manifest.
