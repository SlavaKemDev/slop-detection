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
9. Первоначальная двухчастная схема была методологически неверной: один val
   одновременно выбирал checkpoint, пороги и изображал финальную оценку.
   Реализация заменена на group-disjoint train/calibration/holdout.
10. Oracle GT-area полезен как prior специализации, но не как оценка router.
    Checkpoint эксперта теперь выбирается на примерах, реально направленных
    frozen router; полный deployment policy оптимизируется по actual routes.
11. Calibration выполняет оба эксперта только counterfactually и offline.
    Holdout/test выполняют ровно один expert, поэтому FLOPs-contract не меняется.

## Основание методики

- Jacobs et al., *Adaptive Mixtures of Local Experts* (1991): известное заранее
  разбиение подзадач допустимо для обучения специалистов, но gate и expert
  utility должны оцениваться раздельно:
  https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf
- Bolukbasi et al., *Adaptive Neural Networks for Efficient Inference* (2017):
  network-selection policy оптимизирует системный loss, а обучение policy на
  данных вне expert training уменьшает bias:
  https://arxiv.org/abs/1702.07811
- Riquelme et al., *Scaling Vision with Sparse Mixture of Experts* (2021): top-1
  routing даёт conditional compute, но routing недифференцируем и имеет
  отдельные failure modes:
  https://proceedings.neurips.cc/paper/2021/hash/48237d9f2dea8c74c2a72126cf63d933-Abstract.html
- Guo et al., *On Calibration of Modern Neural Networks* (2017): neural
  probabilities нельзя считать калиброванными по умолчанию; post-hoc calibration
  должна выполняться на выделенных данных:
  https://proceedings.mlr.press/v70/guo17a.html
