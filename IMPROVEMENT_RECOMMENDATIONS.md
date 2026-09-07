# Следующие эксперименты после базового v6

Сначала нужно обучить зафиксированную базовую конфигурацию без дополнительных
изменений. После неё проводить только по одной абляции.

1. Сравнить area-supervision router с utility labels: после cross-fit экспертов
   назначать positive тому эксперту, который даёт больший per-image Dice.
2. Подобрать обучающую границу subtle/obvious среди 5%, 8% и 12%, оставляя
   deployment routing полностью калибруемым по системному AIC.
3. Добавить uncertainty fallback: неуверенные positive отправлять в более
   устойчивый generalist expert, не запускать оба.
4. Сравнить специализацию по площади с generator-aware специализацией.
5. Добавить within-image contrastive loss как train-only head эксперта.
6. Выполнить generator-holdout validation router и каждого assembled route.
7. После нескольких совместимых прогонов применить SWAD/weight soup; inference
   FLOPs от усреднения весов не меняются.

Запрещено добавлять TTA, запуск обоих экспертов или усреднение их logits на
submission: это нарушит hard-routing resource contract.
