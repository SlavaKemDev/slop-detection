# Warm MoE validation degradation — 2026-10-15

The warm MoE reproduced the parent's initial validation score, then lost
localization quality specifically on FLUX. Its epoch1 checkpoint contains a
large, localized BatchNorm running-variance anomaly in the second decoder.
This is an observed state difference, not yet a demonstrated root cause or
reason to change/stop the running experiment.

The checks below read training history and checkpoints **on CPU only** on the
already authorized server. No GPU work, job changes, test analysis, credential
access or checkpoint download to the Mac was performed. Live checkpoint reads
checked file size/mtime stability and allowed short retries during writes.

## Verified lineage and validation

Parent: single-head B4/UNet 768, epoch8 EMA,
SHA256 `bff8a48d0b409d0cfc1b4ccc472f31ffece96c7bda15012ff3849f47dc07d5e0`.
Warm-MoE best at the snapshot: epoch1,
SHA256 `02d789ab503e429cd7ac39cbb6f099a146de96f04909ecf41601d44e66758384`.
Its initialization metadata names that exact parent SHA, epoch8 and EMA state.
Both use manifest SHA256
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
The warm run uses two experts, BF16, batch8, LR5e-5 and EMA decay0.99. The new
optional encoder normalization is absent from these B4 checkpoint arguments;
the B4 default graph is unchanged.

The parent-reported initial AIC was 0.71336753195 versus parent 0.71336794408
(difference about -4.1e-7). Thus cloning/loading the initial experts reproduced
the parent before training; initial duplication itself did not lose quality.

| Native stage2 validation | Parent | Warm MoE epoch1 | Warm MoE epoch2 |
|---|---:|---:|---:|
| AIC | 0.713368 | 0.400557 | 0.399690 |
| Positive Dice | 0.599966 | 0.256270 | 0.256290 |
| Original FPR | 0.120370 | 0.083333 | 0.092593 |
| PS Dice | 0.612030 | 0.597822 | 0.626354 |
| FLUX dev Dice | 0.534117 | 0.138764 | 0.107688 |
| FLUX fill Dice | 0.655593 | 0.025809 | 0.028591 |
| Dice, GT area <1% | 0.359329 | 0.128709 | 0.118588 |
| Mask / class / area thresholds | .95 / 0 / 0 | .8 / .1 / 0 | .6 / 0 / 0 |
| Router validation accuracy | — | 0.814221 | 0.842581 |

Router accuracy is collected over **all known positive validation rows**,
including stage1; it is not a stage2-only accuracy. Predicted router fractions
over all validation images are 0.52646/0.47354 at epoch1 and 0.47919/0.52081 at
epoch2, so there is no observed global one-route collapse. Better routing
accuracy at epoch2 did not recover FLUX localization. The epoch2 class gate is
zero and the degradation remains, so the epoch1 class gate alone cannot explain
the failure.

The matched single-head warm control had epoch1 AIC0.702214/Dice0.595038 and
completed six epochs, with best AIC0.725401 at epoch5. The warm-MoE history had
two epochs at this snapshot; the completed experiment should be compared after
its planned training, rather than stopping it from this diagnostic.

## Finite parameters, anomalous second-decoder BN buffer

Both raw and EMA states in the parent and warm-MoE best contain no nonfinite
tensors. All running variances remain positive; child minimum is approximately
1.3265e-5 raw / 1.3232e-5 EMA. Positivity/finite scanning therefore does not
detect the following anomaly.

Layer: `extra_decoders.0.blocks.4.conv1.1.running_var` — the first BN in the
last upsampling block of expert1. All its 16 channels have EMA variance between
**2.31001e9 and 6.25317e9**. Raw variance in this layer is also elevated
(maximum **100,222.36**) but far below its EMA value.

For channel11 specifically:

| Value | Parent corresponding BN | Warm raw | Warm EMA |
|---|---:|---:|---:|
| Running variance | 0.47340584 | 77,282.98 | 4,822,056,960 |
| Running mean | -0.103966 | -0.168637 | -0.866551 |

The local SMP0.5 UNet defaults to `decoder_use_norm="batchnorm"`, constructing
`nn.BatchNorm2d` without an epsilon override: eps1e-5. All reported variance
ratios use **(new_var+1e-5)/(parent_var+1e-5)**, and mean shifts use
**abs(new_mean-parent_mean)/sqrt(parent_var+1e-5)**. This is not a ratio
artifact from a parent dead channel: the anomalous channel's parent variance
is about0.47, and its epsilon-adjusted ratio is **1.01857e10**.

Across all decoder BN channels, expert0's maximum EMA variance ratio is1.829
and maximum standardized mean shift0.510. Expert1 has maximum ratio1.01857e10
and mean shift3.029; the enormous ratios are localized to the 16 channels in
that last-block BN. The next-largest variance ratio in another expert1 BN is
only about2.026. Some early decoder layers naturally have variances in the
thousands in both parent/child, so absolute variance alone is not a universal
anomaly detector.

BN counters increased by1493 in decoder0 and1495 in decoder1 versus1500 global
optimizer steps. Both experts were updated almost every batch: the observed
problem is not expert starvation. Non-BN EMA state relative L2 change from
the parent was about1.35% for the shared encoder,3.86%/4.32% for decoder0/1,
and3.62%/8.45% for their segmentation heads. These parameter norms do not
establish functional equivalence, but they distinguish the very large BN
buffer change from an equally large parameter-norm change.

## Interpretation and limits

Train-mode BN uses current batch statistics; eval-mode BN uses saved running
statistics. Holding its other terms fixed, the anomalous EMA variance divides
the centered channel11 activation by about100,925 times the parent's divisor.
This gives a concrete mechanism for a train/eval discrepancy in expert1,
consistent with the observed FLUX degradation. It does not establish how the
buffer acquired those values or how much AIC it explains.

The training loss is consistent with that distinction: epoch1 warm-MoE total
is1.047931, including0.2×routerCE0.547477. Removing that explicit CE term leaves
approximately0.938436, versus0.918257 for the single-head control. This small
train-loss difference coexists with the much larger validation gap; it is not
proof that either model has the same learned segmentation function.

Both candidate interactions remain relevant:

- Experts receive conditional subbatches, averaging roughly four examples
  instead of eight. Their BN distributions differ from the shared parent and
  from RGB-predicted eval routes. Ordinary subgroup noise alone is not evidence
  for a billion-fold variance change in one layer.
- Router CE backpropagates through the shared encoder; there is no detach.
  It can change shared features as well as learn the router. The current state
  summary cannot separate this gradient effect from decoder/BN changes.

EMA variance being much larger than raw variance is compatible with a prior
transient spike decaying at different BN/EMA rates. There is no recorded
per-step buffer history to prove that sequence, nor evidence here that the EMA
update implementation caused the anomaly. No BN freeze/reset, feature detach,
normalization change or learning-rate change has been applied by this audit.

After the experiment finishes, the already planned fixed-checkpoint validation
comparison of RGB routing, forced head0/head1 and decoder soup can distinguish
router selection from damaged expert behavior. If a further causal check is
authorized, changing only the identified BN buffer in a copy of the frozen
checkpoint and evaluating at the same fixed thresholds would isolate its
contribution more directly than changing all BN layers and retraining.
All choices remain based on the frozen native train-validation; no GT route
would be available or required for deployment.

Only this Markdown report was added. No additional GPU diagnostic was launched,
the paid training jobs were left running, and no degraded weights were stored
on the Mac. The state snapshot is epoch1 best; it does not describe every
subsequent checkpoint or prove that the experiment cannot recover.
