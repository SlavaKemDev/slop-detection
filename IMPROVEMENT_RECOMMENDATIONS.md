# Следующие эксперименты после базового v6

Сначала нужно обучить зафиксированную базовую конфигурацию без дополнительных
изменений. После неё проводить только по одной абляции.

1. Подобрать `fake_threshold` по цене false-clean на positive, а не по обычной
   classification accuracy.
2. Подобрать границу subtle/obvious среди 5%, 8% и 12% и сравнить routing regret.
3. Добавить uncertainty fallback: неуверенные positive отправлять в более
   устойчивый generalist expert, не запускать оба.
4. Сравнить специализацию по площади с generator-aware специализацией.
5. Добавить within-image contrastive loss как train-only head эксперта.
6. Выполнить generator-holdout validation router и каждого assembled route.
7. После нескольких совместимых прогонов применить SWAD/weight soup; inference
   FLOPs от усреднения весов не меняются.

Запрещено добавлять TTA, запуск обоих экспертов или усреднение их logits на
submission: это нарушит hard-routing resource contract.
