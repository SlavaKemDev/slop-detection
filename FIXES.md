# Изменения в v5 pipeline

Этот список описывает фактические технические изменения текущего bundle. Он не
утверждает, что ветка основана на `slava-fix1`.

## Воспроизводимость

- Код запуска зафиксирован в `code_manifest.sha256`; его SHA совпадает с
  `launch_provenance.json` обученного run.
- Launcher отказывается переиспользовать существующие output/log directories.
- Проверяются SHA donor, его epoch и architecture version.
- Выбранные EMA-веса помещаются в отдельный fresh-init checkpoint без старых
  optimizer/scaler/scheduler states.
- До первого optimizer step сохраняется initial native validation.
- Seed sampler отделён от seed split/augmentation с совместимым fallback.

## Данные

- Используется native RGB pipeline с отдельным корнем масок.
- SHA index, native manifest и health report входят в provenance.
- Split выполняется по группам; preflight fail-closed проверяет отсутствие
  leakage.
- Один augmentation canvas `1024` порождает согласованные RGB, forensic и mask
  views; модель требует forensic-вход заданного размера и не делает скрытый
  fallback на основной RGB tensor.

## Модель и вычисления

- Combined checkpoint с отдельным `forensic_size` получает architecture version
  `5`, чтобы preprocessing contract нельзя было спутать со старым version 3.
- SRM residuals вычисляются grouped convolution в правильном kernel-major
  порядке при сохранении совместимых state keys donor.
- Перед обучением проверяются finite forward/backward, ненулевые обновления
  параметров и равенство исходных EMA-выходов.
- Строгий PyTorch FLOP gate дал `98.630919744 GFLOPs`, то есть модель проходит
  лимит 100 GFLOPs с небольшим запасом.
- Отдельно измерены GPU forward и CPU postprocessing; scopes явно записаны, чтобы
  их не выдавать за end-to-end latency.

## Артефакты

В Git сохранены исходники, тесты и текстовые metadata. Checkpoints, NumPy arrays,
датасеты, logs, submissions, archives и каталог `results/` исключены через
`.gitignore` и не входят в ветку.
