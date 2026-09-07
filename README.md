# slava-moe-v6

Image-level soft-to-hard Mixture of Experts for generated-region segmentation.
The branch keeps the v5 MaxViT/UNet/forensic solution, but trains three complete
experts jointly under a learned three-class router.

## Contract

During training every expert is evaluated and its v5 logits are mixed:

```text
q = softmax(router(image) / temperature)
prediction = q[0] * expert_0(image)
           + q[1] * expert_1(image)
           + q[2] * expert_2(image)
```

The unchanged v5 segmentation/classification objective is applied to the mixed
mask, classification, auxiliary and edge logits. Training then gradually:

- introduces a batch/EMA-level expert-death penalty;
- introduces a per-image routing-entropy penalty;
- lowers softmax temperature;
- interpolates the forward pass to straight-through top-1.

Validation, holdout and test never use the dense mixture. They run the router,
take `argmax`, and execute exactly one expert. Each expert retains its own v5
clean/fake classification head.

## FLOPs

The router is approximately 5 GFLOPs and each expert approximately 92.7 GFLOPs.
Although dense training costs roughly 283 GFLOPs per image, deployed top-1
inference is approximately 97.7 GFLOPs. The strict checker traces all three
possible routes independently and enforces the internal 98-GFLOP ceiling.

```bash
scripts/check_moe_budget.sh
```

## Pipeline

All experiment parameters live in `configs/moe_v6.yaml`.

```bash
scripts/train_moe.sh
scripts/calibrate_moe.sh
scripts/eval_moe.sh
TEST_DATA=/path/to/test TEST_CSV=/path/to/test.csv scripts/predict_moe.sh
```

The split is group-disjoint: train is used for gradient updates, calibration for
checkpoint and threshold selection, and sealed holdout for one-shot evaluation.
The same `deployment.json` is consumed by holdout and competition inference.

No data download or training is triggered by imports or smoke tests.
