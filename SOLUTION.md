# v6: three-expert soft-to-hard MoE

## Expert architecture

Each of the three experts is derived from the best v5 model:

- native RGB and 1024 augmentation canvas;
- MaxViT-T at 576×576;
- raw forensic view at 576×576;
- SRM and Bayar residual features;
- slim UNet decoder `(64, 32, 16, 8, 8)`;
- v5 image-level clean/fake classifier;
- BCE, Dice, Lovász, deep supervision, boundary and negative-area losses.

The slimmer decoder leaves room for the 352×352 router while keeping each expert
inside 90–95 strict GFLOPs.

## Dense training

The router predicts three latent expert probabilities. There are no handcrafted
`subtle/obvious` labels. All expert outputs are mixed with the same probability
vector, and the original v5 loss is evaluated on that mixed prediction.

The routing schedule is continuous in optimizer-step space. It has four parts:

1. soft warm-up with only the v5 task objective;
2. early anti-collapse regularization of aggregate expert usage;
3. entropy reduction and temperature annealing;
4. straight-through interpolation from soft weights to exact one-hot weights.

The normalized losses are:

```text
uncertainty = mean(H(q(x))) / log(3)
expert_death = 1 - H(mean(q(x))) / log(3)
total = v5_loss
      + sharpness_weight * uncertainty
      + balance_weight * expert_death
```

Because the configured microbatch is one image, aggregate usage is estimated
from the current probabilities and a detached EMA of earlier routing. This makes
the anti-death term meaningful without requiring three full experts at a large
GPU batch size. Logs expose entropy, death penalty, temperature, hard-mixture
fraction, mean probabilities, top-1 fractions and EMA usage for every expert.

## Sparse deployment

Deployment is deliberately a different execution graph from dense training:

```text
route = argmax(router(image))
mask_logits, cls_logits = experts[route](image)
```

Only the selected expert is called. Its classification output and mask are then
processed with the pixel, classification and minimum-area thresholds frozen on
calibration. Holdout uses the identical hard graph and policy, without tuning.

## Resource contract

- competition limit: 100 strict GFLOPs;
- internal ceiling: 98 strict GFLOPs;
- router: about 5.0 GFLOPs;
- one expert: about 92.7 GFLOPs;
- deployed route: about 97.7 GFLOPs;
- deployed experts per image: exactly one.

Dense training FLOPs are reported for transparency but are not used to claim
inference compliance. Every possible top-1 route must independently pass the
strict counter.

## Portable data and experiment tracking

The portable `configs/moe_v6.yaml` uses the proven `slava-fix1` bootstrap path:
it downloads and extracts the official train archive only when the prepared
dataset is absent, then builds a metadata index without resaving image pixels.
Explicit image, mask and index paths remain supported by
`configs/moe_v6_hse.yaml` for the offline cluster copy.  Training, calibration
and holdout all resolve the same data contract and rebuild the same
group-disjoint split with the same source-negative settings.

Comet ML is optional and auto-enabled by `COMET_API_KEY`.  It receives the full
resolved configuration, optimizer-step training losses and learning rates,
epoch metrics for the actual hard-top-1 validation graph, route probabilities
and shares, expert-death/uncertainty diagnostics, Dice by GT-area bucket, and
fixed qualitative train/calibration examples.  Local JSON/CSV/NPZ/checkpoint
artifacts remain the source of truth if tracking is disabled or unavailable.
