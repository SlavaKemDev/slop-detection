# Warm MoE validation degradation — 2026-10-15

The warm MoE reproduced the parent's initial validation score, lost FLUX
localization at epochs1–2, then **recovered to AIC0.713109 at epoch3 without a
change to B4 model math or training settings**. CPU snapshots show a localized
second-decoder BN variance anomaly at epoch1 and normal statistics at epoch3.
This temporal association supports a transient-state interpretation; the
original variance spike's cause and its precise metric contribution remain
unproven. No BN fix was applied by this audit.

The checks below read training history and checkpoints **on CPU only** on the
already authorized server. No GPU work, job changes, test analysis, credential
access or checkpoint download to the Mac was performed. Live checkpoint reads
checked file size/mtime stability and allowed short retries during writes.

## Verified lineage and validation

Parent: single-head B4/UNet 768, epoch8 EMA,
SHA256 `bff8a48d0b409d0cfc1b4ccc472f31ffece96c7bda15012ff3849f47dc07d5e0`.
Historical warm-MoE snapshot: epoch1,
SHA256 `02d789ab503e429cd7ac39cbb6f099a146de96f04909ecf41601d44e66758384`.
Current warm-MoE best at the second CPU snapshot: epoch3,
SHA256 `646ef390de43c26cad6dd17dc7aa38e5a6f0ea7f0ce94dbe3abd7bec1ebf385e`.
Both snapshots' initialization metadata names that exact parent SHA, epoch8
and EMA state. **The epoch1 checkpoint was not retained separately:** epoch3
overwrote `best.pth`. Its historical SHA and numeric summaries remain in this
report; the old tensor values are unavailable for a retrospective intervention.
Both use manifest SHA256
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
The warm run uses two experts, BF16, batch8, LR5e-5 and EMA decay0.99. The new
optional encoder normalization is absent from these B4 checkpoint arguments;
the B4 default graph is unchanged.

The parent-reported initial AIC was 0.71336753195 versus parent 0.71336794408
(difference about -4.1e-7). Thus cloning/loading the initial experts reproduced
the parent before training; initial duplication itself did not lose quality.

| Native stage2 validation | Parent | Warm MoE epoch1 | Warm MoE epoch2 | Warm MoE epoch3 |
|---|---:|---:|---:|---:|
| AIC | 0.713368 | 0.400557 | 0.399690 | 0.713109 |
| Positive Dice | 0.599966 | 0.256270 | 0.256290 | 0.620636 |
| Original FPR | 0.120370 | 0.083333 | 0.092593 | 0.162037 |
| PS Dice | 0.612030 | 0.597822 | 0.626354 | 0.622260 |
| FLUX dev Dice | 0.534117 | 0.138764 | 0.107688 | 0.565905 |
| FLUX fill Dice | 0.655593 | 0.025809 | 0.028591 | 0.675525 |
| Dice, GT area <1% | 0.359329 | 0.128709 | 0.118588 | 0.370747 |
| Mask / class / area thresholds | .95 / 0 / 0 | .8 / .1 / 0 | .6 / 0 / 0 | .95 / 0 / 0 |
| Router validation accuracy | — | 0.814221 | 0.842581 | 0.849568 |

Router accuracy is collected over **all known positive validation rows**,
including stage1; it is not a stage2-only accuracy. Predicted router fractions
over all validation images are 0.52646/0.47354 at epoch1 and 0.47919/0.52081 at
epoch2, so there is no observed global one-route collapse. Better routing
accuracy at epoch2 did not recover FLUX localization. The epoch2 class gate is
zero and the degradation remains, so the epoch1 class gate alone cannot explain
the failure.

At epoch3, positive localization and every listed family recover, while FPR
is worse than the parent; the resulting AIC is near the parent rather than
better. Later saved-history AIC is0.71173877114 at epoch4 and0.71093656413 at
epoch5. The history at the second CPU snapshot contains epochs1–5; epoch6 was
in progress according to the parent, and best remained epoch3.

The matched single-head warm control had epoch1 AIC0.702214/Dice0.595038 and
completed six epochs, with best AIC0.725401 at epoch5. Compare the final
experiments after the MoE's planned training and existing posthoc policy sweep.

## Epoch1: finite parameters, anomalous second-decoder BN buffer

Both raw and EMA states in the parent and historical epoch1 warm-MoE snapshot
contain no nonfinite tensors. All running variances were positive; its minimum was approximately
1.3265e-5 raw / 1.3232e-5 EMA. Positivity/finite scanning therefore does not
detect the following anomaly.

Layer: `extra_decoders.0.blocks.4.conv1.1.running_var` — the first BN in the
last upsampling block of expert1. At epoch1 all its 16 channels had EMA variance between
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
artifact from a parent dead channel: the historical anomalous channel's parent variance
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
establish functional equivalence, but they distinguish the historical very
large BN buffer change from an equally large parameter-norm change.

## Epoch3: the same layer returns to ordinary scale

The one later CPU check read the actual epoch3 best checkpoint and confirmed
that both its complete raw and EMA states contain no nonfinite tensors.
For the same 16-channel layer:

| Variance/statistic | Parent EMA8 | Warm raw3 | Warm EMA3 |
|---|---:|---:|---:|
| Variance minimum | 0.473406 | 0.634946 | 0.637578 |
| Variance median | 2.776058 | 2.585588 | 2.578274 |
| Variance maximum | 9.499670 | 9.962997 | 9.966414 |
| Epsilon-adjusted ratio minimum | 1 | 0.645434 | 0.655532 |
| Epsilon-adjusted ratio median | 1 | 0.974074 | 0.970079 |
| Epsilon-adjusted ratio maximum | 1 | 1.341223 | 1.346782 |
| Parent-variance-weighted ratio | 1 | 0.977216 | 0.978174 |
| Maximum standardized mean drift | 0 | 0.208658 | 0.209517 |
| Channel11 variance | 0.473406 | 0.634946 | 0.637578 |

The weighted ratio is `sum(new_var+eps)/sum(parent_var+eps)`, equivalent to
weighting per-channel ratios by `parent_var+eps`. These absolute values and
epsilon-adjusted ratios confirm that the observed epoch1 anomaly is absent
from the epoch3 best, rather than hidden by a different ratio denominator.

## Interpretation and limits

Train-mode BN uses current batch statistics; eval-mode BN uses saved running
statistics. Holding its other terms fixed, the historical anomalous EMA variance divided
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

EMA variance being much larger than raw variance at epoch1, followed by normal
raw/EMA statistics and recovered FLUX Dice at epoch3, is compatible with an old
transient contribution decaying away. EMA decay0.99 over the additional3,000
training steps reduces a fixed old EMA component by about8.05e-14; a5e9
contribution would then be about0.0004, before adding subsequent raw states.
This is a consistency calculation, not a reconstruction of the unrecorded
per-step event. The original spike's source and any connection to the separate
cold-resume NaN remain unknown. No BN freeze/reset, feature detach,
normalization change or learning-rate change has been applied by this audit.

### Backend evidence

PyTorch2.5.1's `_select_batch_norm_backend` explicitly excludes BF16 input from
both cuDNN and MIOpen, then falls back to Native. Thus the model's BF16 CUDA BN
path should be investigated as native CUDA, including its channels-last path;
these observations do **not** establish a cuDNN BN bug. Disabling cuDNN is not
a supported remedy for the identified BF16 BN state anomaly. This source
selects a backend and does not identify which operation produced the spike.
[Primary source: PyTorch2.5.1 Normalization.cpp, lines445–486](https://raw.githubusercontent.com/pytorch/pytorch/v2.5.1/aten/src/ATen/native/Normalization.cpp).

After epoch6 finishes, the priority remains the existing fixed-checkpoint
validation comparison of RGB routing, forced head0/head1 and decoder soup.
The historical epoch1 checkpoint is unavailable, so no retrospective
epoch1-buffer intervention was performed or is proposed. The recovered epoch3
state supplies no basis for a new BN fix before the final policy comparison.
All choices remain based on the frozen native train-validation; no GT route
would be available or required for deployment.

Only this Markdown report was added. No additional GPU diagnostic was launched,
the paid training jobs were left running, and no degraded weights were stored
on the Mac. This report retains numeric observations from epoch1 and the
subsequent epoch3 best; it does not claim a proven root cause or permanent
stability from those two snapshots.
