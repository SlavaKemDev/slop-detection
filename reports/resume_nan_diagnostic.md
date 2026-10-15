# Resume NaN diagnostic — 2026-10-15

The resumed MoE (epoch6 → epoch7, BF16, batch8) logged NaN in its first
four-step report and was stopped before saving another checkpoint. The preserved
epoch6 model, EMA and optimizer tensors are finite and the last-checkpoint SHA
is unchanged. The running four-step mean does not identify whether the first
forward was invalid or an earlier backward/update made subsequent batches bad.

Subsequent allowed TRAIN-only server diagnostics, reported by the parent:

| Check | Result |
|---|---|
| Raw / EMA / Adam tensors | All finite |
| Adam `exp_avg_sq` negative elements | 0 |
| BatchNorm running variances | Finite and positive |
| Bayar off-center sum minimum absolute value, raw / EMA | About 0.103 / 0.0977 |
| Raw + restored optimizer, batch1 | 16 finite update steps |
| Raw + fresh moments, batch1 | 16 finite update steps |
| EMA + fresh moments, batch1 | 16 finite update steps |
| Expert coverage in batch1 diagnostics | Both experts visited |
| Batch8 diagnostic reproduction | Not checked yet |

These Bayar sums are far from zero; CUDA reduction rounding near 1e-6 cannot
bridge that margin. The earlier near-singular-denominator hypothesis is ruled
out for this starting checkpoint. Negative Adam moments/BatchNorm variance and
a generally unusable raw checkpoint are also unsupported by these observations.
Batch1 success does not reproduce the failed batch8 training operation.

The native stage2 baseline replay at inference defaults produced AIC
0.713365830 versus the original 0.713367944 (difference about -0.0000021).
That train-validation observation makes batch/cuDNN numerical differences an
inadequate explanation of the large externally reported discrepancy. No
contest-test signal is used to select a change.

## Immediate protection

`aic.engine.train_one_epoch` now rejects a nonfinite total loss before backward,
including batch number and loss components in the exception. With the default
gradient clipping and disabled GradScaler (BF16/FP32), nonfinite gradient norm
also raises before the optimizer, scheduler or EMA can advance. Enabled FP16
GradScaler retains its normal overflow skip and scale backoff.

The tests start with populated SGD momentum and a real EMA, then inject either
a NaN forward loss or a finite scalar with NaN backward. Both must preserve
parameters, optimizer state, scheduler and EMA; the loss case must never enter
backward. A separate enabled-CPU-GradScaler test verifies that gradient overflow
skips the optimizer step and halves the scale rather than raising at clipping.
CPU provides the scaler-control regression; it does not establish CUDA kernel
stability. A failed train forward can already update BatchNorm buffers in
memory, so a failed run must restart from the preserved on-disk checkpoint.

## Diagnostic versus actual resume: code comparison

`scripts/diagnose_training_resume.py` and `aic.engine.train_one_epoch` both
enter train mode, use BF16 autocast with disabled GradScaler for this checkpoint,
force known positive source routes and randomly route clean examples. They
use the same segmentation loss and router CE weight, unscale/clip at norm1,
then AdamW and the restored scheduler clock. The diagnostic intentionally
preserves the parent batch8 LR/schedule even when its batch size is overridden
to one. Fresh cases clear moments; the restored-optimizer case does not.

Meaningful differences remain:

1. **Mixed routes within a batch.** Batch1 visits one decoder per step. Visiting
   both experts across 16 separate steps does not exercise a single forward/
   backward with both decoder branches and shared encoder gradients. Batch8
   usually does. BatchNorm sample statistics, convolution algorithms and
   reduction/gradient accumulation shapes also change with batch size. A
   batch-dependent numerical failure is therefore the leading unresolved
   mechanism, rather than a demonstrated bug in routing or BatchNorm.
2. **Training tensor/RNG replay.** Both scripts recreate the same seeded sampler
   from the fixed TRAIN manifest. They do not restore epoch6 RNG states. The
   six DataLoader workers receive whole batches: batch1 and batch8 distribute
   images differently, consuming different per-worker augmentation streams
   after the first image. Random clean routes and train dropout/drop-path also
   consume CUDA RNG differently. Even identical sampled row IDs would not
   establish identical augmented tensors or stochastic forward masks.
3. **EMA update.** Actual training calls `ema.update(model)` after a successful
   optimizer/scheduler step. The diagnostic does not maintain/update an EMA.
   The implementation reads raw state and writes a separate model deepcopy;
   it has no normal path that mutates raw parameters. Treat it as a lower
   priority difference unless storage aliasing or a failing update is observed.
   EMA initialization used for one diagnostic case is distinct from this
   per-step EMA operation.
4. **Checks and timing.** The diagnostic checks individual outputs, buffers,
   gradients and post-update tensors, synchronizing more often than training;
   actual training now fails fast on loss/gradient norm. These checks locate
   failures but are not a substitute for matching the batch. A gradient norm
   itself can overflow even if each individual gradient is finite.

## Smallest next check

Run the existing diagnostic at **batch8, four TRAIN steps**, starting with raw
weights plus the restored optimizer from the preserved checkpoint. This is a
reproduction check, not an additional experiment/epoch. Retain its existing
row IDs, per-batch routes, loss components and failure-stage diagnostics.
Reload the checkpoint before each subsequent case. No new data, learning-rate
change, Bayar clamp or architecture change is justified by the batch1 result.

If batch8 fails, compare only one axis using the **same materialized augmented
batch**: BF16 versus FP32, or normal mixed forced routes versus all-head0 and
all-head1. Pure routes are a diagnostic of the computation graph; they must not
be adopted as an inference policy or use GT at inference. If mixed routes alone
fail, inspect the shared encoder gradient path and indexed mask assembly. If
both pure routes fail in BF16 but not FP32, inspect the first nonfinite module/
backward operation before changing model math. If all batch8 diagnostic steps
are finite, first match the original worker/augmentation/RNG state as far as
available and include the omitted EMA update before increasing run length.

The local installed SMP 0.5.0 source does not support the proposed
`encoder_weights=None` parameter-order explanation for `timm-efficientnet-b4`:
the legacy encoder is constructed identically before a separate state load,
and its RGB input channels remain three. No module is replaced by that load.
The same package versions and saved optimizer tensor shapes still matter, but
the successful raw/restored-optimizer steps make a gross optimizer-map mismatch
less likely. An optimizer can only cause this NaN after an update; it cannot
explain an already invalid first loss from a freshly loaded model.

This report update performed no remote action, `.env` read, GPU run or code
change. The server results above were supplied by the parent from allowed
TRAIN-only diagnostics. The exact NaN origin remains unproven. Submission
export remains once per completed experiment, from its best VAL checkpoint;
diagnostic steps and intermediate epochs do not trigger ZIP creation.
