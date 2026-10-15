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
| Separate baseline-EMA warm MoE, actual BF16 batch8 training | Completed 6/6 epochs; best epoch3 AIC0.713108743 |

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
Batch8 also exercised mixed-route forward/backward successfully in this bounded
diagnostic. It did not reproduce the original NaN, and did not establish a fix
or full-epoch stability. The later ordinary guarded resume did fail numerically,
as recorded below. The separate completed warm MoE uses a different
baseline-EMA parent and is not a reproduction of the cold epoch6 resume.

The native stage2 baseline replay at inference defaults produced AIC
0.713365830 versus the original 0.713367944 (difference about -0.0000021).
That train-validation observation makes batch/cuDNN numerical differences an
inadequate explanation of the large externally reported discrepancy. No
contest-test signal is used to select a change.

## Guarded actual resume: numerical failure recurred

After the six-epoch warm MoE finished, the ordinary cold-MoE epoch6 → 7 resume
ran at BF16/batch8 on instance56007062 with the new guards. The parent reports
finite running-loss logs at step4 (**0.9842**) and step21 (**1.0495**), followed
by **exit1** with `RuntimeError` for a nonfinite total gradient norm in
`torch.nn.utils.clip_grad_norm_` called by `aic.engine.train_one_epoch`.

No epoch7 checkpoint was saved. The protected original epoch6 best/last remain
unchanged. The guard prevented the failing optimizer/scheduler/EMA update; it
is detection/protection, not a fix for the underlying numerical instability.
Keep it enabled. Earlier successful updates in the incomplete epoch are not a
completed training result.

The failure location is more specific than the original running NaN log: this
step reached clipping after the finite-loss check and backward. It still does
not establish whether individual gradients were NaN/Inf or a norm reduction
overflowed over otherwise finite gradients. The supplied logs do not identify
the exact failing tensor/operator or prove that its mechanism is identical to
the initial unguarded attempt. Four-step diagnostics were insufficient to rule
out the later training failure.

The cold experiment is frozen at its best completed epoch6, AIC0.69120423851.
Its EMA/saved-threshold submission was validated, logged to Comet and saved on
the Mac at `artifacts/experiments/b4-768-moe/b4-768-moe.zip`, SHA256
`8a3e2cce959e502d379abdbd80e64bc7637e4b917d2758a7a66aba973b2d8073`.
This is not an epoch7 result or evidence of a successful resume. The separate
warm-MoE run completed all six epochs, best epoch3 AIC0.71310874297 and last
epoch6 AIC0.71073260356; see `final_experiments.md` for its frozen ZIP.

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

## Remaining evidence needed

The planned guarded resume has now been attempted and failed; repeating it
unchanged or disabling the guard is not supported by these observations. Keep
the protected epoch6 source files and the failure log. No moment reset, LR
change, Bayar clamp or architecture fix is justified as a demonstrated remedy.

If a further numerical investigation is authorized, it needs the failing
materialized augmented RGB/GT/labels/routes and available RNG state, together
with individual-gradient finiteness/norm information. Compare that same batch
before/after backward/update from the protected checkpoint, including the real
trainer's EMA operation and whether it leaves raw state unchanged. Only then
vary one axis, such as BF16/FP32 or mixed/pure forced routes. Pure routes remain
a computation diagnostic, never a GT-dependent inference policy. This report
update did not run another diagnostic or change training code.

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
the guarded-resume failure and protected-checkpoint status were supplied by the
parent. Completed-run metrics were checked against local training histories.
The exact NaN origin remains unproven. Submission
export remains once per completed experiment, from its best VAL checkpoint;
diagnostic steps and intermediate epochs do not trigger ZIP creation.

## Extended 128-step TRAIN diagnostic and finite-norm fallback

The original four-step test was extended to 128 batches, batch8/BF16 on the
same protected epoch6 checkpoint and manifest. Each case stopped at its first
failure, without exporting or modifying model checkpoints. The JSON is saved
locally at `artifacts/final-metrics/moe-resume-diagnostic-b8-128/diagnostic.json`
and in [Comet](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/37263396cfb74cb4941c51f8f99d871f).

| Independent case | Successful steps | First failing step | Evidence |
|---|---:|---:|---|
| Raw + restored Adam | 90 | 91 | 29 named parameter gradients contain NaN/Inf; loss remains finite |
| Raw + fresh moments | 58 | 59 | Every gradient element passes `isfinite`; FP32 total L2 norm is nonfinite |
| EMA + fresh moments | 10 | 11 | Every gradient element passes `isfinite`; FP32 total L2 norm is nonfinite |

Thus a nonfinite total norm alone was insufficient to distinguish two
mechanisms. The new `clip_gradients` helper leaves ordinary Torch clipping
unchanged. Only when its nonfinite-norm exception occurs over **entirely finite**
gradient tensors, it recomputes the global L2 norm in FP64 and clips with that
finite norm. True NaN/Inf still raises before Adam/scheduler/EMA. This repairs
overflow of the norm reduction; it does **not** establish a remedy for the
29 invalid gradients in the restored-optimizer case. Synthetic CPU tests cover
normal-path bit equality, nonzero correctly clipped gradients around `1e20`,
NaN/Inf protection, and unchanged enabled-GradScaler skip/backoff.

A diagnostic-only policy then cast BatchNorm module inputs to FP32 and restored
their output dtype. All three batch8 cases failed on the **first forward with
CUDA OOM**, before any update. Peak allocation reached the 24 GB device limit;
there are no successful stability observations for this policy. Saved JSON:
`artifacts/final-metrics/moe-resume-diagnostic-b8-bn32-128/diagnostic.json`,
[Comet](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/86f05d7da28542d48f91241d11a04b43).
Do not report it as a fix or deploy it. For `BatchNormAct2d`, these hooks also
change the fused activation/dropout arithmetic and can change the CUDA backend;
even a successful future test would identify a module policy, not one isolated
kernel fault.

Separately, the MaxViT@512 pilot from ImageNet completed epoch1 with AIC
0.37220012347003567, then stopped at a nonfinite total gradient norm during
epoch2, after the step821 log. Its checkpoint remains epoch1; it did not finish
the planned ten epochs. This pilot predates the finite-norm fallback and did
not record individual-gradient finiteness, so its failure cannot be assigned
to either of the two mechanisms above. Its aborted-attempt best-epoch
predictions were preserved and validated; no losing model weights were
downloaded to the Mac.
