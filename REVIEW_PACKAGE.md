# Continuation launcher review package

Scope: file-based review against immutable baseline `work/v5_wavelet_followup_20260905`.
The checkout is not a Git repository. Runtime outputs, cache files, this review document,
and `code_manifest.sha256` itself are intentionally outside the code-manifest payload.

## Baseline comparison

- 44 non-cache baseline files were copied.
- 41/44 copied files remain byte-identical to the baseline.
- `aic/train.py` has the approved sampler-only override: optional `--sampler-seed`,
  fallback to `--seed`, and one changed sampler-construction argument.
- `tests/test_wavelet_train.py` adds two narrow regression tests for default compatibility
  and deterministic distinct sampler sequences.
- `code_manifest.sha256` was regenerated for this scoped delta.
- No other existing Python, JSON, test, or Slurm launcher from the baseline was edited.

## New files (`/dev/null` in the baseline)

| File | SHA256 | Responsibility |
|---|---|---|
| `continuation_experiment.py` | `6d36be758e454a1570aabf307b572d73666405fdf94a7dc0a6aa50d29398b39d` | Exact recipes including sampler seed 43, selected-EMA derived init, fail-closed provenance/output checks, training dispatch |
| `continuation_preflight.py` | `688394a79fec6a6f3554662fdd1027132be18c5598b33ba89b3e661464878788` | In-allocation V100 FLOPs/latency, finite batch-12 step, data protocol and zero-step EMA parity gates |
| `run_continuation_train.sbatch` | `18adb955bf05605a400287da625d067d4172b5776994d2f0c63c753edafdad84` | 4-hour, one-V100, eight-CPU offline launcher for either approved arm |
| `tests/test_continuation_contract.py` | `ef15579f0f9a0a157f34dc9ee0c553b50675bf14076e7081265fb8025e67ce33` | Exact args including global seed 42/sampler seed 43, donor/EMA/provenance/output/resource rejection contracts |
| `tests/test_continuation_preflight.py` | `08735770f4174d51959e853fd7e9a3e0602d39f175bc66f2ffc1bdf695d10bec` | Tensor parity and exclusive failure-report contracts |

## Copied-counterpart diff

```diff
--- work/v5_wavelet_followup_20260905/aic/train.py
+++ work/v5_day_continuations_20260905_r1/aic/train.py
@@
+ parser.add_argument("--sampler-seed", type=int, default=None, ...)
+ def _resolved_sampler_seed(args):
+     return args.seed if args.sampler_seed is None else args.sampler_seed
- make_balanced_sampler(..., args.seed, ...)
+ make_balanced_sampler(..., _resolved_sampler_seed(args), ...)
```

The complete regenerated manifest SHA256 is
`2221fce27f83e069325961bb62bafcd5c2cdeda90566a3bb2961a71954b8b3ed`.

Changed copied-file hashes:

- `aic/train.py`: `0a85f198caf3c1fce3a5fac6846718139b8f366aea7381f6da716bb1c00d3a22`
- `tests/test_wavelet_train.py`: `38e318913210180642385ada75ca79545c1e17a30e11c76d09be40c078d93693`

## Reviewer commands

```bash
python continuation_experiment.py combined --print-command
python continuation_experiment.py wavelet --print-command
python -m pytest tests/test_continuation_contract.py tests/test_continuation_preflight.py \
  tests/test_wavelet_train.py::test_sampler_seed_defaults_to_global_seed_without_changing_validation_seed \
  tests/test_wavelet_train.py::test_sampler_seed_override_is_deterministic_and_changes_sampled_indices -q
sha256sum --check --quiet code_manifest.sha256
bash -n run_continuation_train.sbatch
```

Submission remains a separate root action after staging and review:

```bash
sbatch --export=ALL,CONTINUATION_ARM=combined run_continuation_train.sbatch
sbatch --export=ALL,CONTINUATION_ARM=wavelet run_continuation_train.sbatch
```
