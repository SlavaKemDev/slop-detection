# MaxViT с отдельной forensic-веткой

Рецепт подготовлен 15 октября 2026 в `slava-stage2-eda-moe`. Это адаптация
архитектурной идеи из `slava-fix1`, **без её обученных stage1-весов**: состав
train-групп всех предков старых весов относительно финальной validation не
подтверждён. Новый запуск начинает encoder от ImageNet и использует только
сохранённый финальный manifest.

## Гипотеза

Текущий входной stem сжимает RGB/SRM/Bayar обратно в три канала перед encoder.
Отдельная ветка сохраняет нормальный RGB-вход предобученного encoder и
передаёт высокочастотные признаки непосредственно decoder. Ветка получает
raw RGB 0–1, восстановленный до encoder-specific нормализации: 9 SRM + 3 Bayar
канала → абсолютное значение → average pooling4 → Conv/BN/SiLU на 16 каналов
→ bilinear resize → zero-initialized 1×1 fusion в последний UNet feature.
В начальный момент fusion не меняет RGB-предсказание.

Только новый Bayar инициализирован равномерно: каждый из 24 off-center весов
равен 1/24, center0 перед ограничением. Начальная сумма равна1, вместо
случайной суммы малых чисел. Это обоснованная инициализация, **не доказанный
фикс** предыдущих численных сбоев. Legacy stem/Bayar и инференс существующих
checkpoints сохраняют прежний путь. Fusion разрешена только single-head UNet.

Dice в этом рецепте усредняется только по непустым GT. BCE и image-level
classification продолжают обучаться на clean-примерах; all-negative batch даёт
нулевой Dice с сохранённым графом. Stage2 lightfreq сохраняет JPEG85–100 p0.2
и убирает blur/noise/downscale; stage1 сохраняет base-аугментации.

Это **совместная проверка рецепта**, не абляция одного фактора: изменяются
место forensic fusion, её инициализация, Dice, разрешение/ширина decoder,
длительность обучения и stage2 frequency-аугментации.
Причинный вклад каждого изменения по одному итоговому AIC установить нельзя.

## Запуск и проверка

`bash scripts/train_final_maxvit_fusion.sh` на согласованном GPU-сервере:
MaxViT-T@576, slim UNet `(64,32,16,8,8)`, 16×16 000 samples,
batch8/workers6, decoder/classifier/forensic LR2e-4,
encoder LR4e-5 (`encoder_lr_scale=0.2`), EMA0.99,
75% stage2 / 30% clean, тот же grouped manifest SHA
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
Существующий output не перезаписывается; при отсутствии index launcher
останавливается, а не скачивает данные. Comet project:
`aiijc26-slava-stage2-eda-moe`, run `maxvit-576-fusion-posdice`.

Меньший encoder LR перенесён из `slava-fix1`: старые `_make_optimizer` и
`configs/train_best.yaml` использовали то же отношение0.2 и base LR2e-4.
Новый decoder/forensic начинает со случайных весов, encoder — с ImageNet;
разные скорости дают новым слоям больше свободы при сохранении pretrained
признаков. Это часть совместного рецепта, не доказанный самостоятельный выигрыш:
пониженный LR может замедлить освоение stage2-признаков. При default scale1
legacy AdamW сохраняет прежнюю единственную группу и порядок параметров;
существующий LambdaLR умножает обе новые base LR на один warmup/cosine factor.

Длиннее обучаем только этот ещё не запущенный fresh-рецепт: 256 000 draws
вместо 120 000 у пилота дают в ожидании около 6.9 прохода по stage2 positives
и 3.8 по выбранным stage1 positives. Это ещё одно отличие совместного рецепта,
а не измеренный самостоятельный эффект количества update. Ожидаемые примерно
два часа на текущей RTX4090 стоят около $0.9 и входят в общий лимит $20.

Локальный smoke без pretrained download сравнил геометрию на синтетическом
RGB. Full-decoder512 дал 91.395183616 GFLOPs; slim-decoder576 —
**93.005325888 GFLOPs** и 30 887 835 параметров, позволяя увеличить число
входных пикселей на 26.6%. Slim640 дал 119.915540736 GFLOPs и исключён.
`img_size=576` передаётся tu-encoder при его создании; размер и decoder widths
восстанавливаются из checkpoint во всех inference builders. Это не замер
полного пути до PNG и не подтверждение 50 ms на H100;
аппаратный замер пропущен по указанию пользователя. Результат сохранён в
`artifacts/final-metrics/maxvit-fusion-resolution-profile.json` и
`artifacts/final-metrics/maxvit-576-fusion-flops.json`.

На момент подготовки записи реального обучения и validation этого варианта
ещё нет. Выбор эпохи/порогов — только по прежней stage2 train-validation;
после завершения создаётся один ZIP лучшей эпохи. Все реальные результаты
добавляются в `final_experiments.md`; test не участвует в выборе рецепта.
