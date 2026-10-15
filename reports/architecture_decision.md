# Stage2: architecture decision, 15 October 2026

First compare a single expert and a supervised two-head MoE using exactly the
same fixed grouped manifest. Use EfficientNet-B4 + UNet at 768 for the initial
budgeted run. The higher-resolution alternative is B3 at 896. All checkpoints
and thresholds must be selected on held-out stage2 training groups; no test
observations or previous test-tuned policies enter the choice.

## Why this experiment

The complete server-side train GT scan supersedes the initial 512-mask sample
for area statistics: all 4,782 stage2 masks are nonempty, median area is
**2.155%**, and 1,350/4,782 (**28.23%**) are below 1%. The 84,667 unique positive
stage1 masks have median area **15.140%**. With weights by edit rows, the medians
are 15.785% for stage1 versus 2.139% for stage2. Full statistics are recorded in
[stage1 EDA](stage1_eda.md) and [stage2 EDA](stage2_eda.md). JPEG, PNG value and
resize-roundtrip findings still describe the bounded pixel sample, not a full
pixel audit. Stage1 train-validation ablation in [FINDINGS.md](../FINDINGS.md)
showed that reducing the same mit_b2 from 512 to 256 hurt AIC by 0.13–0.15.
Mask resize roundtrip alone cannot
measure loss of forensic evidence in the RGB input. Therefore preserving more
RGB pixels is a defensible hypothesis, and 768 offers useful FLOPs headroom.

Stage2 has PS, FLUX.1 dev and FLUX.1 Fill dev examples. A shared encoder learns
common visual evidence; two independent decoder/head pairs specialize in
PS plus stage1 versus FLUX. A GAP + linear router consumes shared RGB features.
At inference it selects exactly one decoder for each image. The clean/fake
classification head is shared to reduce classifier drift between specialists.
The default one-head architecture retains the original parameter names and
two-output API. Training can force the known positive family, supervise router
cross entropy on those positives, and randomly send clean examples to either
head. Inference receives only RGB and never the family label.

The 4,782 physical original files reduce to 1,702 common scenes after removing
hash prefixes; all 1,702 scenes occur in all generator families. Different
filenames do not imply disjoint content. Every related scene must remain in one
split. The grouped validation split, hard RGB routing during evaluation and
per-family Dice are essential. High family accuracy alone does not establish
that MoE helps; compare actual AIC with the single-head baseline, and retain the
baseline if routing loses.

## Current evidence and controlled follow-ups

The completed single-head B4@768 pilot selected stage2 held-out train-validation
**AIC 0.7133679440795548, Dice positive 0.599966, FPR clean 0.12037 at epoch 8**.
Its full budget was 10 epochs. The completed warm-single control improves that
same validation AIC to **0.7254006577463293 at warm epoch5**; the warm-MoE
comparison is still running. These are allowed train-validation results,
not leaderboard results or proof of a gain on another image domain.

A separate warm-start pair uses `scripts/train_final_warm_moe.sh`:
single-head control versus two independent family heads, both initialized from
the same completed baseline EMA checkpoint, **6 epochs × 12,000 samples,
LR5e-5**. Both retain base augmentation, 75% stage2/30% clean sampling and the
fixed manifest. Decoder/head parameters and BN buffers are cloned into both
MoE branches while its router stays freshly initialized. Known positive
families visit different heads and clean routes are random, so identical
initial weights do not imply identical gradients. Tests verify independent
updates after different family batches. Initial native validation uses the
parent thresholds; an AIC deviation above 0.01 aborts transfer before training,
allowing small BF16 differences from routed subbatch sizes.

The single-head control has completed **6/6 epochs**. Its initial AIC exactly
matched the parent, 0.7133679440795548; best epoch5 has Dice positive
**0.604209084218689**, source FPR **0.09259259259259259**, mask/class/min-area
**0.95/0/0**. Last epoch6 AIC is **0.7248334041548722**. Best and last are
downloaded and SHA-verified on the Mac. The completed run's frozen best-EMA
submission contains 1,890 validated native binary PNGs; its checkpoint and ZIP
hashes are recorded in [final experiments](final_experiments.md) and
[Comet warm-single](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/6c098665dfe94c3fbc0f0ad58e876be8).
The observed AIC increase is **+0.012032714 on the same holdout**; Dice for
edits below 1% decreases from 0.359329 to 0.339992. There is no independent
paired confirmation or claim of a public-best result. The existing
[scene-bootstrap limits](validation_uncertainty.md) still apply, including
selection optimism not covered by a CI conditional on chosen weights/thresholds.

Warm-MoE is active within its 6-epoch budget: initial AIC ≈0.71336753,
epoch1 ≈0.400557, epoch2 ≈0.399690 and epoch3 **0.7131087429660858**.
Router accuracy around 0.84 is over labelled positives of both stages and
does not establish useful localization. The run is incomplete; it has not
established a gain over the warm-single control. See the separate
[warm-MoE diagnostic](warm_moe_diagnostic.md) for the early-epoch findings.
Each completed experiment gets one ZIP from its own best-validation checkpoint;
intermediate epochs save checkpoints without test inference.

A fifth posthoc policy, `rgb_calibrated`, is prepared alongside `rgb_hard`,
`head0`, `head1` and `soup05`. Different decoder probability calibration is
a reason to compare two mask thresholds while keeping one shared class gate
and min-area gate. It retains the same frozen EMA-derived encoder, RGB router
and two heads; no retraining is involved. Threshold selection uses the
**predicted RGB route from the same forward that selected the decoder**.
GT/source-family never supplies that route; labelled training-validation
masks are used only to score the threshold candidates.

The fifth policy reuses CPU `rgb_hard` statistics and router predictions,
so it adds no model forward. Native-size Dice/area columns are selected per
predicted route and the existing scalar tuner scores the shared gates.
Deployment saves numeric `threshold_expert0` and `threshold_expert1` in
`checkpoint["best"]`, plus legacy `threshold = threshold_expert0`.
Predict and benchmark choose the route threshold after native probability
resize, retain the shared gates, and reject malformed pairs or single-head
checkpoints with a pair. Predict also rejects a scalar mask-threshold override.
Older checkpoints without either field retain the scalar inference path;
the scalar baseline replay audit explicitly rejects expert thresholds.

This expands 19 mask thresholds to 19×19 = 361 pairs. With 13 class and
3 min-area gates, it searches **14,079 policies instead of 741** per frozen
checkpoint on the same grouped validation. The larger search increases
selection optimism: a conditional validation score or scene-bootstrap for
already chosen weights/thresholds is not independent confirmation of a gain.
The real calibrated sweep has **not run**; no validation or test improvement
is claimed. CPU fixtures at commit `75cbe3e` verified brute-force agreement,
scalar-policy containment, predicted-route/cache alignment and hook cleanup,
batch1/batch2 native PNG replay, exports and guards. That local suite had
73 tests: 69 PASS and four SKIP; it does not establish H100 latency.

An optional separate recipe, `scripts/train_final_lightfreq.sh`, changes only
stage2 train frequency augmentation to JPEG q85–100 with probability 0.2,
removing the Blur/Noise/Downscale OneOf. Geometry/color settings, stage1 base
augmentation, sampler and manifest remain the same. It repeats the selected
pilot architecture from scratch with the same 10-epoch budget. This hypothesis
has **not been trained**; preserving tiny edit evidence may also increase
compression shortcuts or false positives. It is not combined with a sampler
change when attributing an effect to frequency augmentation.

`scripts/train_final_maxvit.sh` also prepares a MaxViT-T @512 control using
ImageNet encoder initialization, without a competition-trained stage1 ancestor.
It retains the B4 pilot's fixed manifest, 10 × 12,000 draws, batch8, LR2e-4,
EMA0.99 and base augmentations; it changes the backbone, input size and the
backbone's required input normalization. This is the next prepared control
after cold-MoE resume and **has not been trained**.
The historical stage1 result below motivates the comparison, while the measured
91.227936 GFLOPs fits the model-forward budget. Neither its final-stage accuracy
nor its H100 runtime has been established. Old competition-trained weights are
not used: their ancestor training groups would have to be audited against the
current held-out scenes, even if subsequent fine-tuning uses the current split.

Commit `c4ba2b5` adds opt-in `encoder_normalization=True` to this MaxViT
launcher. The datasets continue returning legacy ImageNet-normalized RGB.
Before the forensic stem, the model converts that input with
`gain = ImageNet_std / expected_std` and
`bias = (ImageNet_mean - expected_mean) / expected_std`. This TF MaxViT tag
expects RGB mean/std `(0.5, 0.5, 0.5)` / `(0.5, 0.5, 0.5)`; its preprocessing
metadata comes from the local timm registry, without a config download.
The saved checkpoint flag is replayed by predict, evaluation and benchmark.
Warm-start/resume reject a normalization mismatch. Its affine buffers are
nonpersistent; normalization settings are reconstructed from checkpoint args.

The default remains `False`, including old B4 checkpoints without that field:
their input path and state keys remain unchanged. A CPU size32 regression
with the loaded warm-single best confirms bitwise legacy B4 behavior after
this change. It does not test MaxViT training or full-size CUDA behavior.

## Measured compute

Local CPU, PyTorch 2.5.1 / SMP 0.5.0, no pretrained download, batch 1,
`torch.utils.flop_counter.FlopCounterMode`. These are complete model forwards
including forensic stem, shared clean/fake head, router and selected decoder.
Both decoder branches have the same structure; the routed measurement selects
expert 1 by fixed router bias. UNet channels are `(256,128,64,32,16)`.

| Encoder | Size | Heads stored | Strict GFLOPs per image | Parameters |
|---|---:|---:|---:|---:|
| EfficientNet-B4 | 512 | 1 | 37.343864 | 20,226,411 |
| EfficientNet-B4 | 512 | 2 | 37.343866 | 22,904,382 |
| MaxViT-T 512 | 512 | 1 | 91.227936 | 33,425,387 |
| MaxViT-T 512 | 512 | 2 | 91.227938 | 36,578,110 |
| EfficientNet-B3 | 768 | 2 | 69.791642 | 15,623,262 |
| EfficientNet-B3 | 896 | 2 | 94.992835 | 15,623,262 |
| EfficientNet-B3 | 1024 | 2 | **124.071136: over limit** | 15,623,262 |
| EfficientNet-B4 | 768 | 2 | **84.015902** | 22,904,382 |

The MaxViT figures above predate the opt-in input-affine change. They are
architecture-forward measurements, not a new deployment timing result for
the normalized, still-untrained control. `benchmark_final.py` replays the
saved normalization flag when measuring a future trained checkpoint.

The extra stored decoder does not multiply deployed cost. The selected route
has under 100 GFLOPs. This does **not** establish the 50 ms H100 requirement:
RGB decoding, normalization, routing dispatch, model, native resize and PNG
output still require timing on the target hardware. CPU timing is not evidence
for H100 latency. No paid H100 instance has been rented; the user ruled out
that expense. HSE SSH timed out, so H100 availability there and
the 50 ms requirement remain unverified.

## Historical evidence worth keeping

[FINDINGS.md](../FINDINGS.md) records stage1 MaxViT-T @512 AIC 0.9045 versus
EfficientNet-B4 0.8306. These numbers compare old recipes, not final-stage
quality; these are historical stage1 train-validation results, not test scores.
Source-clean JPEG differences and repeated originals/masks were
measured leakage risks; fixed grouping and matched compression are retained.
Nanobanana pseudo masks slightly lost to the labelled-only control (0.8279 vs
0.8306), and longer training of the same recipe stalled while training loss
kept falling. Neither is an economical first stage2 experiment.

The archived stage1 train-calibration analysis in `.agents/CONTEXT.md` also
records failure of an unsupervised dense MoE. Three latent experts collapsed
into one argmax route;
balancing average probabilities did not prevent hard expert death. The rescued
two-expert RGB router produced AIC 0.91319, below always using expert 0 at
0.92371; even the GT oracle over those experts reached only 0.93651. A later
soft-to-hard conversion also damaged Dice. These numbers describe historical
train-calibration diagnostics, not stage2 test evidence or final-stage scores.
The new experiment uses explicit family specialization from the first
training step and always validates the
actual hard inference path.

## Coordination and exclusions

The requested node_repl knowledge service returned the peer context saved at
`artifacts/coordination/mv-context.md`. Peer `codex-timur` owns native ROI/top-K
MaxViT1024 ablations; this branch does not duplicate that work. Historical
`mv-moe` explored compression-domain experts and compatible weight soups. Its
context includes stage1 test-derived observations and tuning: those counts,
routes, thresholds and reported test scores are not used to select this final
solution. Compression experts, soups and capped gates remain optional future
train-validation hypotheses, not features of this first experiment.

## Checks and remaining limits

`tests/test_routed_model.py` verifies old one-head state/output compatibility,
one encoder and only the selected decoder executed in RGB eval, and gradients
through both decoders plus router on a mixed forced-routing batch. A routed
autocast dtype allocation bug was fixed before the MoE run; all **five routed
tests passed on the server**, including CUDA mixed routes. These checks establish execution
and gradient behavior, not router generalization or H100 latency.

All **three EMA tests passed on the RTX4090 server**. Fifty varying FP32 updates
with parameters, BN/SRM buffers and integer counters matched the legacy
sequential implementation exactly after every update (`torch.equal`). Batched
`foreach_mul_` then `foreach_add_` preserves the operation order; low precision,
dtype mismatches and shared floating storage retain the legacy path. The
already running baseline keeps its loaded implementation through completion.

All **six warm-start checks passed on the server**, including CUDA FP16/BF16,
both forensic-stem configurations, mixed routes and the paired single control.
Cloned zero-step outputs match the parent within precision tolerances; this is
distinct from the EMA bitwise-equality check. Parent tensor keys/shapes/dtypes
and manifest are validated before transfer, and rejected transfers leave the
target unchanged.

`tests/test_final_engine.py` verifies the exact expected mass of each
stage/positive-clean sampling stratum, native Dice/area after the same resize
and threshold order as inference (including GT/RGB size mismatch), and router
cross entropy applied only to known training-family labels while clean routes
remain valid. The initial pilot's local unittest suite had **48 tests: 44 pass and four
skip**; the server CUDA checks above cover hardware-specific cases separately.
The synthetic end-to-end routed smoke also passes without downloading data or
pretrained weights. Tests cover
unchanged archive/HF metadata and folds, and train labels when resize or
augmentation removes the entire edit; native validation retains its labels.
