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
| Raw + restored optimizer, batch8 | 4/4 finite update steps, total loss 0.88433–1.53358 |
| Raw + fresh moments, batch8 | 4/4 finite update steps, total loss 0.87922–1.46174 |
| EMA + fresh moments, batch8 | 4/4 finite update steps, total loss 0.90934–1.35355 |
| Batch8 route counts head0/head1, steps1–4 | 6/2, 3/5, 4/4, 8/0 in all three cases |
| Separate baseline-EMA warm MoE, actual BF16 batch8 training | Parent reports finite progress at steps21 and41 |

The saved batch8 evidence is
`artifacts/final-metrics/moe-resume-diagnostic-b8/diagnostic.json`, logged in
[Comet](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/ddf6655660924498830253f22cc561ca).
It records epoch6 source SHA256
`c3858d5f0c6f7c3692cc82f4ced4d9ccb4f66e0d279462621e3e85a0ea8f1fd1`,
the unchanged manifest SHA, 41,232 TRAIN rows, BF16/CUDA, batch8, six workers,
seed42 and four steps per case. Each case independently reloads its source.
Sampled row IDs and routes match across the three cases. The two raw-model
cases have identical first loss before their old/fresh optimizers can diverge. No validation or
contest-test examples are accessed by this diagnostic.

These Bayar sums are far from zero; CUDA reduction rounding near 1e-6 cannot
bridge that margin. The earlier near-singular-denominator hypothesis is ruled
out for this starting checkpoint. Negative Adam moments/BatchNorm variance and
a generally unusable raw checkpoint are also unsupported by these observations.
Batch8 now also exercises mixed-route forward/backward successfully. The old
NaN has **not reproduced**; this is not evidence that its cause was identified
or fixed. Four finite steps cannot establish full-epoch stability. The separate
warm-MoE progress uses a different baseline-EMA parent and is not a reproduction
of the cold epoch6 resume.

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

1. **Batch size and mixed routes were tested.** Batch1 visits one decoder per
   step, while batch8 can exercise both branches and shared encoder gradients.
   The new batch8 checks successfully did so at steps1–3 in all three cases,
   followed by a pure-head0 batch at step4. There is no evidence from these
   results to blame mixed routing or batch8 itself for the original NaN.
2. **Training tensor/RNG replay.** Both scripts recreate the same seeded sampler
   from the fixed TRAIN manifest. They do not restore epoch6 RNG states. The
   six DataLoader workers receive whole batches: the earlier batch1 checks
   distributed images differently from batch8. The new batch8 cases agree in
   row IDs/routes with one another, but the original failed process did not
   save its materialized inputs or stochastic state. Identical sampled row IDs
   alone would not establish identical augmented tensors or dropout masks.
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

## Smallest next step

After the current warm-MoE experiment completes, resume ordinary epoch6 → 7
training with the new loss/gradient fail-fast guards, retaining the protected
original epoch6 best/last checkpoints. They have not been overwritten by the
failed run or in-memory diagnostics. A successful short diagnostic does not
justify claiming a fix, resetting moments, changing LR, clamping Bayar or
changing the architecture. No additional diagnostic run is currently needed.

If the actual resume fails again, retain the first failing batch's materialized
augmented RGB/GT/labels/routes and available RNG state. Reload the protected
checkpoint and compare the same batch before/after backward/update, including
the real trainer's per-step EMA operation. Check whether EMA updates leave raw
state unchanged. Only then vary one axis, such as BF16/FP32 or mixed/pure forced
routes, while holding the input tensors fixed. Pure routes remain a computation
diagnostic, never a GT-dependent inference policy. This distinguishes replay/
augmentation differences and EMA parity from a reproducible model operation.

The local installed SMP 0.5.0 source does not support the proposed
`encoder_weights=None` parameter-order explanation for `timm-efficientnet-b4`:
the legacy encoder is constructed identically before a separate state load,
and its RGB input channels remain three. No module is replaced by that load.
The same package versions and saved optimizer tensor shapes still matter, but
the successful raw/restored-optimizer batch1 and batch8 steps make a gross
optimizer-map mismatch less likely. An optimizer can only cause this NaN after
an update; it cannot
explain an already invalid first loss from a freshly loaded model.

This report update performed no remote action, `.env` read, GPU run or code
change. Batch8 results were read from the saved local TRAIN-only diagnostic;
warm-MoE progress and preserved-checkpoint status were supplied by the parent.
The exact NaN origin remains unproven. Submission
export remains once per completed experiment, from its best VAL checkpoint;
diagnostic steps and intermediate epochs do not trigger ZIP creation.
