# Реализованные safeguards

- Правильная ветка `slava-moe-v6` создана от `tiom4eg-v5-combined`.
- Ошибочной ветки `slava-moev6` не существовало ни локально, ни на origin.
- FLOPs считаются строгим `FlopCounterMode`, а не MAC-библиотекой.
- Внутренний fail-fast потолок равен 98, а не 100 GFLOPs.
- Проверяются clean, subtle и obvious paths по отдельности.
- Expert checkpoints обязаны иметь version 6, правильную роль, размер 576,
  decoder channels и отсутствующую внутреннюю classification head.
- Router обучается на входе 576 с тем же internal resize до 352, который
  используется в assembled inference; скрытого preprocessing shift нет.
- Expert train sets пересекаются вокруг границы маршрутизации.
- Один group-disjoint split детерминированно создаёт train, calibration и
  sealed holdout для всех трёх моделей.
- Expert checkpoint selection использует manifest реальных решений frozen
  router, а не oracle route по GT area.
- Полный набор router/pixel/min-area thresholds выбирается совместно только на
  calibration и сохраняется единым `deployment.json`.
- Holdout evaluator не содержит grid search; predictor обязан загрузить тот же
  deployment-файл и использует общую функцию native postprocessing.
- Конкурсный test не используется в train/eval коде.
- Submission predictor сохраняет routing counts в `routing_report.json`.
