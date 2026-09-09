# slava-moe-v6

> The separated EfficientNet-B3 scout + two independently fine-tuned heavy
> experts pipeline lives in [`aic/scout_moe/README.md`](aic/scout_moe/README.md)
> and is configured by
> [`configs/slava_moe_v7/pipeline_hse.yaml`](configs/slava_moe_v7/pipeline_hse.yaml).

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

## Vast.ai / portable online run

All experiment parameters live in `configs/moe_v6.yaml`; the shell command only
selects a pipeline stage.  The portable config leaves dataset paths empty.  On
the first train/calibration/holdout invocation the existing `slava-fix1`
bootstrap code therefore downloads `train_stage1`, extracts it under `data/raw`
and creates the metadata-only index under `data/index`.  All three operations
are resumable/idempotent.  Allow roughly 90 GB of free disk during download and
extraction.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Optional: without this variable training simply runs without Comet.
export COMET_API_KEY='...'
# export COMET_WORKSPACE='...'

python -m aic.launch --config configs/moe_v6.yaml --stage budget
python -m aic.launch --config configs/moe_v6.yaml --stage train
python -m aic.launch --config configs/moe_v6.yaml --stage calibrate
python -m aic.launch --config configs/moe_v6.yaml --stage holdout
```

The train stage records batch/epoch losses, learning rates, routing entropy,
expert usage/death diagnostics, hard-top-1 validation metrics, area-bucket
Dice, and the same fixed train/calibration images every epoch.  A resumed run
reuses the Comet experiment key stored in `logs/slava-moe-v6/comet.json`.
Checkpoint upload is opt-in: set `publishing.hf_repo` in YAML and provide
`HF_WRITE_TOKEN`.  Large checkpoints are not uploaded to Comet unless
`comet.comet_log_checkpoints` is enabled.

The complete sequence may also be run with the convenience scripts:

```bash
scripts/train_moe.sh
scripts/calibrate_moe.sh
scripts/eval_moe.sh
TEST_DATA=/path/to/test TEST_CSV=/path/to/test.csv scripts/predict_moe.sh
```

## Existing HSE offline data

`configs/moe_v6_hse.yaml` retains the explicit `/scratch/ws/aaturevich-aic`
paths.  The SLURM scripts use that config and explicitly disable network-backed
tracking.  This keeps compute nodes from attempting a dataset or pretrained
weight download.

```bash
sbatch scripts/slurm/moe_v6_train.sbatch
```

The split is group-disjoint: train is used for gradient updates, calibration for
checkpoint and threshold selection, and sealed holdout for one-shot evaluation.
The same `deployment.json` is consumed by holdout and competition inference.

No data download or training is triggered by imports, dry runs, or smoke tests.

## MoE v6 hard-route finetune

`configs/moe_v6_finetune.yaml` starts a new run from
`checkpoints/slava-moe-v6/last.pth`. It restores model weights only, freezes the
router and expert 1, masks expert 1 out of top-1 routing, and trains experts 0
and 2 with a fresh low-learning-rate optimizer. Before training, the frozen
router assigns every unaugmented train image to a cached hard route. The sampler
then balances routes 0/2 while preserving the configured positive/negative mix;
the balanced loss also gives both represented routes equal weight inside a
batch. Inference remains sparse: the router and exactly one of the two active
experts are evaluated.

```bash
# Prints the full YAML-derived command and does not load data/checkpoints.
python -m aic.launch --config configs/moe_v6_finetune.yaml --stage finetune --dry-run

# Four finetune epochs, then frozen calibration and one-shot holdout evaluation.
python -m aic.launch --config configs/moe_v6_finetune.yaml --stage all
```

The source checkpoint directory is never overwritten. Finetune checkpoints,
logs, calibration policy, and holdout report are written under the separate
`slava-moe-v6-finetune` paths. To continue an interrupted finetune, set
`finetune.resume` to its `last.pth`; this restores its optimizer and scheduler.
Route caching and both validation passes print forced `tqdm` progress even when
stdout/stderr are redirected to a log. Set `training.validation_progress: false`
to suppress them.
