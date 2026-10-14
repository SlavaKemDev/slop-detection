# Stage2: architecture decision, 14 October 2026

First compare a single expert and a supervised two-head MoE using exactly the
same fixed grouped manifest. Use EfficientNet-B4 + UNet at 768 for the initial
budgeted run. The higher-resolution alternative is B3 at 896. All checkpoints
and thresholds must be selected on held-out stage2 training groups; no test
observations or previous test-tuned policies enter the choice.

## Why this experiment

The new [sample EDA](stage2_eda.json) contains 512 unique train masks. Median
mask area is 2.26%, versus the historical stage1 15.8%; 130/512 masks are below
1%. Stage1 ablation in [FINDINGS.md](../FINDINGS.md) showed that reducing the same
mit_b2 from 512 to 256 hurt AIC by 0.13–0.15. Mask resize roundtrip alone cannot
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

The extra stored decoder does not multiply deployed cost. The selected route
has under 100 GFLOPs. This does **not** establish the 50 ms H100 requirement:
RGB decoding, normalization, routing dispatch, model, native resize and PNG
output still require timing on the target hardware. CPU timing is not evidence
for H100 latency.

## Historical evidence worth keeping

[FINDINGS.md](../FINDINGS.md) records stage1 MaxViT-T @512 AIC 0.9045 versus
EfficientNet-B4 0.8306. These numbers compare old recipes, not final-stage
quality. Source-clean JPEG differences and repeated originals/masks were
measured leakage risks; fixed grouping and matched compression are retained.
Nanobanana pseudo masks slightly lost to the labelled-only control (0.8279 vs
0.8306), and longer training of the same recipe stalled while training loss
kept falling. Neither is an economical first stage2 experiment.

The archive in `.agents/CONTEXT.md` contains a stronger reason to avoid an
unsupervised dense MoE. Three latent experts collapsed into one argmax route;
balancing average probabilities did not prevent hard expert death. The rescued
two-expert RGB router produced AIC 0.91319, below always using expert 0 at
0.92371; even the GT oracle over those experts reached only 0.93651. A later
soft-to-hard conversion also damaged Dice. The new experiment uses explicit
family specialization from the first training step and always validates the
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
through both decoders plus router on a mixed forced-routing batch. No model
quality, router generalization or H100 end-to-end latency has been established
by these smoke checks.

`tests/test_final_engine.py` verifies the exact expected mass of each
stage/positive-clean sampling stratum, native Dice/area after the same resize
and threshold order as inference (including GT/RGB size mismatch), and router
cross entropy applied only to known training-family labels while clean routes
remain valid. The full local unittest suite runs 24 tests: 23 pass and one
optional `datasets` integration test is skipped. The synthetic end-to-end routed
smoke also passes without downloading data or pretrained weights. Tests cover
unchanged archive/HF metadata and folds, and train labels when resize or
augmentation removes the entire edit; native validation retains its labels.
