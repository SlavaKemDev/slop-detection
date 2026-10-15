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
место forensic fusion, её инициализация, Dice и stage2 frequency-аугментации.
Причинный вклад каждого изменения по одному итоговому AIC установить нельзя.

## Запуск и проверка

`bash scripts/train_final_maxvit_fusion.sh` на согласованном GPU-сервере:
MaxViT-T@512, 10×12 000 samples, batch8/workers6, LR2e-4, EMA0.99,
75% stage2 / 30% clean, тот же grouped manifest SHA
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
Существующий output не перезаписывается; при отсутствии index launcher
останавливается, а не скачивает данные. Comet project:
`aiijc26-slava-stage2-eda-moe`, run `maxvit-512-fusion-posdice`.

Локальный smoke на одном синтетическом RGB512, без pretrained download:
`FlopCounterMode` дал **91.395183616 GFLOPs** model forward и 33 427 371
параметр. Это не замер полного пути до PNG и не подтверждение 50 ms на H100;
аппаратный замер пропущен по указанию пользователя. Результат сохранён в
`artifacts/final-metrics/maxvit-fusion-flops.json`.

На момент подготовки записи реального обучения и validation этого варианта
ещё нет. Выбор эпохи/порогов — только по прежней stage2 train-validation;
после завершения создаётся один ZIP лучшей эпохи. Все реальные результаты
добавляются в `final_experiments.md`; test не участвует в выборе рецепта.
