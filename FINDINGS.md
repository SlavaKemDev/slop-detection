# Findings: slava-moe-v6

1. Лучший v5 использовал native/augmentation canvas 1024, но реальный RGB и
   forensic tensors 576. Поэтому MoE наследует 576px inference, а не полный
   MaxViT-1024, который не проходит FLOPs.
2. Уменьшение decoder channels до `(64,32,16,8,8)` снижает один expert с
   98.6309 до 92.7067 strict GFLOPs, не меняя MaxViT encoder и forensic recipe.
3. Router с входным downsample 352 и depths `(2,2,3,3)` занимает 5.0013 GFLOPs.
4. Итоговый worst route равен 97.7080 GFLOPs и удовлетворяет дополнительному
   внутреннему ceiling 98 GFLOPs.
5. Архитектура является настоящим image-level hard-routed MoE: `subtle` и
   `obvious` — содержательные обучаемые эксперты; clean является early exit.
6. Старый classification gate не переиспользуется. Он находился после полного
   encoder/decoder forward и не мог выбирать/экономить экспертный compute.
7. Для устойчивости оба эксперта видят negative, а positive train ranges имеют
   overlap. Жёсткое непересекающееся разделение сделало бы router error слишком
   дорогой.
8. Реального качества пока нет: все числа в этой ветке до обучения относятся
   только к вычислительному контракту, а не к AIC.
