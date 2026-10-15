# Resume NaN diagnostic — 2026-10-15

The resumed MoE logged NaN in its first four-step report and was stopped before
saving another checkpoint. The parent reports that the preserved epoch6 model,
EMA and optimizer tensors are finite and the last-checkpoint SHA is unchanged.
This does not yet identify which first forward/backward/optimizer step fails.
It also does not show that the saved checkpoint itself contains NaN.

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

## Bounded next checks on the agreed server

Use one fixed **training** minibatch and reload the preserved checkpoint before
each precision/mode comparison. No new training epoch, dataset or test access
is needed to locate the first failure.

1. Separate the first forward loss from the first backward and optimizer
   update. The four-step running mean cannot reveal whether batch1 was already
   invalid or a previous gradient/update made later batches invalid. Check
   normalized RGB, masks, mask/class/router logits and individual loss parts.
2. Compare raw model versus EMA in eval and train mode, FP32 versus BF16. A
   finite EMA validation does not validate raw train-mode branches. A hook on
   the first module with nonfinite output localizes a forward failure; anomaly
   detection on a finite-loss backward localizes a backward failure. Hooks and
   anomaly mode are temporary diagnostics, not a normal training recipe.
3. Finite-state scanning should additionally check Adam `exp_avg_sq >= 0` and
   BatchNorm `running_var >= 0`, and compare optimizer tensor shapes/order with
   `named_parameters()`. A finite negative variance is not a valid square-root
   input. Negative running variance affects eval rather than ordinary train
   BatchNorm, so it is a narrower hypothesis if only train mode fails.
4. Inspect `stem.bayar.weight` off-center sums plus `1e-8` on the actual device,
   minimum absolute denominator and maximum normalized filter magnitude.
   `BayarConv2d` divides signed weights by this unconstrained sum. Finite stored
   weights do not bound the division or its derivative when the sum nearly
   cancels; CUDA reduction rounding could differ. This is a candidate mechanism,
   **not a demonstrated cause**. Do not clamp/reparameterize weights before
   measuring it, because that would change the trained model's behavior.

The local installed SMP 0.5.0 source does not support the proposed
`encoder_weights=None` parameter-order explanation for `timm-efficientnet-b4`:
the legacy encoder is constructed identically before a separate state load,
and its RGB input channels remain three. No module is replaced by that load.
The same package versions and saved optimizer tensor shapes still need checking
on the server. The optimizer can only cause this NaN after an update; it cannot
explain an already invalid first loss from a freshly loaded model.

No remote action, `.env` read or actual checkpoint/GPU run was performed for
this local guard and analysis. The exact NaN origin remains unproven until the
first failing forward/backward/update is observed.
