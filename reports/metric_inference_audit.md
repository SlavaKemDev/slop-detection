# Baseline metric / inference audit — 2026-10-15

The code audit did not identify a wrong AIC formula, native-mask alignment, CSV
order or baseline weight selection. The real-checkpoint replay now confirms
that batch 1 with nondeterministic cuDNN reproduces the saved batch-8,
deterministic validation AIC within **0.000002114**. This measured backend
difference does not explain the substantial gap to the externally reported
score. That conclusion is limited to this checkpoint and allowed validation.

No contest-test RGB, prediction distributions or hidden labels were used in
this audit or its diagnostic script. The user-reported public score,
0.5369753315822737, is context only: no threshold, model, sampler or experiment
winner is selected using it. The real-checkpoint replay ran on the agreed
server using the fixed train-validation only.

## Frozen baseline and validation

Source: the allowed training history
`artifacts/final-metrics/b4-768-single-history.json` and the deployment metadata
fields of `artifacts/baseline/run.json`.

| Item | Value |
|---|---|
| Encoder / decoder | timm-efficientnet-b4 / UNet, one head, forensic stem |
| Input / layout / AMP | 768, channels-last, BF16 |
| Selected epoch / state | 8 / EMA |
| Checkpoint SHA256 | `bff8a48d0b409d0cfc1b4ccc472f31ffece96c7bda15012ff3849f47dc07d5e0` |
| Full manifest SHA256 | `2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329` |
| Stage2 validation | 1,921 edited + 432 original rows, 156 canonical scenes |
| Frozen mask / class / min-area thresholds | 0.95 / 0 / 0 |
| Saved native stage2 AIC, batch8 / deterministic=True | 0.7133679440795548 |
| Mean positive Dice | 0.5999663362082059 |
| Original FPR | 0.12037037037037036 = 52 / 432 |
| Positive Dice, GT area <1% | 0.35932879580358434 |
| Dice PS / FLUX dev / FLUX fill | 0.61203 / 0.53412 / 0.65559 |

Epochs 9 and 10 have lower validation AIC (0.71198 and 0.70862), consistent with
selecting epoch 8. Stage1 negative FPR is logged separately and does not replace
stage2 originals in the final checkpoint/threshold objective.

## Checked code paths

- `STATEMENT.md` defines mean per-image Dice on nonempty GT and FPR where the
  predicted region is at least 1% of a clean image. `aic.engine.aic_from_stats`
  computes those means and their harmonic mean; it does not pool positive
  pixels across images. A hand fixture (positive Dice 1 and 0; clean predicted
  areas 1% and 0.99%) gives Dice 0.5, FPR 0.5, AIC 0.5.
- `aic.train.main` collects the EMA model when EMA is enabled, then slices the
  fixed validation rows to stage2 and calls `tune_thresholds(..., neg_kinds=None)`.
  Thus the historical stage1-only negative selector is not applied here.
- Native `collect_val_stats` reads GT with `>128`, aligns GT to edited RGB using
  nearest interpolation if necessary, and resizes probabilities to the native
  RGB size with linear interpolation **before** thresholding. `aic.predict`
  follows the same probability resize, threshold and area/class suppression.
  Existing native fixture tests include mismatched GT/RGB dimensions.
- Validation `ManipulationDataset` and inference `TestDataset` decode PIL RGB,
  use the same linear square resize and ImageNet normalization. Neither applies
  EXIF transposition. Stage2 validation is unaugmented and not recompressed.
  The coordinate frame is the edited RGB, rather than its differently sized
  pre-edit original.
- `aic.predict` defaults to EMA, restores the saved architecture, BF16 and
  channels-last layout, and enters eval mode. The recorded submission inference
  used EMA epoch8 at the saved thresholds. The inference code commit was
  `86dba4f`; relevant single-head behavior agrees with the audited code.
- Both loaders preserve row order. Prediction uses `shuffle=False`, no
  `drop_last`, and maps a monotonically increasing index to the input CSV.
  Empty/duplicate image paths and colliding filename stems are rejected before
  export. Unreadable validation and inference inputs fail rather than silently
  substituting an image. A wrong path prefix would fail opening the file.
- A local, synthetic ten-image check found validation and inference input
  tensors bitwise equal. Actual `aic.predict` batch1 PNGs matched native
  `collect_val_stats` batch4 per-image Dice/area and native dimensions/order.
  These were synthetic files, not contest images or real GPU weights.

## Confirmed difference and bounded diagnostic

`aic.engine.set_seed` sets `cudnn.benchmark=False` and
`cudnn.deterministic=True`; training calls it. `aic.predict.main` does not set
these flags. The supplied baseline metadata also records inference batch1
versus training validation batch8. Eval BatchNorm uses saved running statistics,
so batch dependence is not expected from training BatchNorm; convolution/AMP
rounding can still depend on batch shape/backend algorithms.

`scripts/audit_validation_inference.py` reuses `aic.train.collect_val_stats`,
`aic_from_stats` and the existing manifest-bound stage2 validation loader. It
requires the baseline single-head EMA, an untruncated native validation and
the exact manifest SHA; it uses only the checkpoint's saved thresholds, with
no search grid or override. No weights or data are downloaded.

First run: batch1, deterministic=False, benchmark=False, matching fresh
inference defaults. If absolute AIC difference from the saved value is at most
0.002, the other three passes are skipped. Otherwise run batch8/deterministic=True
(published validation settings), batch1/True and batch8/False. This costs
2,353 image evaluations initially and at most 9,412, each at one frozen threshold.
Wall-clock cost is recorded rather than inferred from unsynchronized training
phase timings.

Each case writes ordered CSV and compressed NPZ with path, canonical scene,
source, native label, Dice, predicted area and class probability. JSON records
checkpoint/manifest hashes, backend versions/flags, scalar metrics, differences
from the first pass and clean false-alarm flips. Scene IDs support the
cluster bootstrap of the unchanged row-weighted objective described below.
Comet logs through variables inherited from
`scripts/run_comet.sh`, without reading credentials in the assistant process.

## Measured baseline replay

The first case evaluated the same 2,353 native-size stage2 validation rows with
EMA epoch8 and the frozen mask/class/min-area thresholds 0.95/0/0. It used
batch1, `cudnn.deterministic=False`, `cudnn.benchmark=False`, BF16 and
channels-last; Torch 2.5.1+cu124, CUDA 12.4 and cuDNN 90100.

| Metric | Saved batch8 / deterministic=True | Replay batch1 / deterministic=False |
|---|---:|---:|
| AIC | 0.7133679440795548 | 0.7133658304295752 |
| Positive Dice | 0.5999663362082059 | 0.5999633460871314 |
| Source FPR | 0.12037037037037036 | 0.12037037037037036 |

AIC delta is **−2.113649979595955e−6**. The replay took 101.198 seconds; this
validation runtime is not an H100 end-to-end submission latency measurement.
Since the first case agreed within the predeclared 0.002 tolerance, the other
three backend combinations were skipped. Per-image differences from the saved
batch8 run were not exported, so no per-image equality or false-alarm-flip count
between those two runs is claimed. The replay's `paired_difference_from_b1_det0`
zeros compare the first case with itself.

Results: `artifacts/final-metrics/baseline-inference-audit/audit.json` and
`b1_det0.csv`; [Comet replay](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/b0ad6fca1bc74429866708209df9d840).
This removes a substantial validation-score shift from the checked inference
backend as an explanation of the reported gap; it does not establish the cause
of quality on another image distribution.

## Validation limitations, separate from a pipeline bug

The accompanying `validation_leakage_audit.md` finds no cross-fold canonical
group, path, model-input byte-SHA or original decoded-pixel-SHA overlap. Its
pixel audit finds that the 432 clean validation rows contain 170 unique RGB
images in 156 scenes. Clean rows are provided originals paired with edits;
they are not an independent sample of all possible clean image sources.
Repeated scene/image rows make naive independent-row confidence intervals
too optimistic. The [uncertainty analysis](validation_uncertainty.md) uses
2,000 joint bootstrap draws of the 156 scenes with seed42, retaining all
edits and cleans of each sampled scene. The unchanged row-macro AIC is
0.7133658304, with percentile 95% CI **[0.676545, 0.750042]**. Original-RGB
macro and equal-scene macro are descriptive alternatives (AIC 0.720276 and
0.728540), not replacements for the fixed objective. Deduplicating only clean
RGB changes AIC by just +0.000893910.

Masks <1% are already a weak validation slice (Dice 0.3593). Selection across
epochs and a 741-policy threshold grid on the same holdout can also produce
selection optimism. The bootstrap is conditional on the fixed weights,
selected epoch and selected thresholds; it does not account for that selection
optimism, repeated training or a change in clean-image domain. Neither
observation establishes the cause of the external score, and neither
authorizes calibration from contest test predictions.

The ongoing warm-single run has reached epoch2 with AIC 0.7162785079383437,
a small provisional increase over the baseline. Training is incomplete; this
does not establish an improvement beyond holdout variation. Final model
selection remains by validation after all planned training is complete.
Following the user's current instruction, each experiment gets one submission
ZIP after that run has fully completed, using its best-validation checkpoint
and saved thresholds. Intermediate epochs save checkpoints only. The epoch2
ZIP was already prepared before this clarification and does not set a policy
for subsequent epochs.

## Local verification and outstanding evidence

The new synthetic diagnostic test checks native macro scoring, path/scene
order, safe non-pickle NPZ export, restoration of backend flags, one-pass skip
and all four combinations when the saved score differs. It, the Comet resume
regression and the six current `test_final_engine` tests pass on CPU (8 total).

The Comet continuation regression uses the actual trainer with a tiny CPU
convolution and synthetic fixed manifest: an epoch1 checkpoint resumes at
epoch2 through `ExistingExperiment` with the same `comet.json` key and restored
optimizer steps. Old checkpoints do not save RNG/augmentation/sampler state;
resume restores weights/optimizer/scheduler/scaler but is not a bitwise
continuation of the interrupted random sequence.

The actual baseline-checkpoint BF16/CUDA replay is complete as recorded above.
H100 latency remains unchecked. This documentation update did not launch GPU
work, read `.env`, change the manifest or alter the running paid instances.
