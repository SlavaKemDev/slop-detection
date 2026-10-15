# Fixed two-pass ROI inference hypothesis

This recipe is declared before its validation run. Results are pending. It changes inference only: no training, extra weights, test-derived decisions, GT routing, or threshold-dependent ROI selection.

The parent is the completed `b4-768-single-warm` best epoch 5 EMA, selected on the existing native stage2 training-validation split (AIC 0.7254006577463293). Its checkpoint SHA256 is `ab79781587ba17e1d55f567ba89a2221163076a9d7e71dffdbbb18593dda035a`. The exact manifest remains `2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`. The parent architecture and training resolution stay unchanged in checkpoint metadata; a separate versioned inference policy must describe both actual passes.

The single proposed policy is:

1. Decode native RGB with the submission's existing color/orientation convention. Resize RGB to 448 square, apply the existing ImageNet normalization, and run the same frozen B4/UNet with its forensic stem. Compute sigmoid in FP32, then resize the coarse probability map to native dimensions with OpenCV linear interpolation.
2. Select exactly one native window of width `min(640, W)` and height `min(640, H)` maximizing the sum of raw coarse probabilities. The implementation computes these unnormalized box sums with a float64 integral image, equivalent to a top-left-anchored box filter restricted to valid, unpadded window origins. Break ties by the first row-major maximum. Selection uses RGB predictions only and is independent of the eventual mask threshold.
3. Extract that window from the original RGB pixels, resize to 640 square, and run the same weights again with the same normalization, precision and layout policy. Resize the refined FP32 sigmoid map to the window's native dimensions. Replace coarse probabilities inside the window; retain coarse probabilities everywhere else. No blending or additional ROI variants are proposed.
4. Use the coarse classifier probability. Apply one frozen scalar mask threshold and the shared classifier/minimum-area gates after the complete native probability map has been assembled. Evaluate the predefined threshold-tail policy through the existing native `ValStats`/AIC code; never select a crop using GT or an optimized threshold.

Validation and submission must call one shared native-RGB inference helper. The native validation callback must replace the ordinary forward **before** `collect_val_stats` runs a model on its resized batch. Adding two passes after the existing 768 forward would execute three model calls and exceed 100 GFLOPs. Recovering a crop from an already resized image would also defeat the intended preservation of native detail. The default single-pass path must retain its current behavior.

A synthetic CPU smoke measured one fresh, single-expert B4/UNet with `encoder_weights=None`, the existing forensic stem and full decoder widths. It used the same model for both calls, FP32 inputs, evaluation mode and PyTorch `FlopCounterMode`, without data or downloaded weights:

| Model input | Strict model GFLOPs |
| --- | ---: |
| 448 square | 28.592857664 |
| 640 square | 58.346280512 |
| Both calls | **86.939138176** |

The ignored local evidence is `artifacts/final-metrics/b4-roi448-640-flops.json`. This measures the model forwards, including their stem and classifier. It does not measure the future native-RGB helper, decoding, resizing, box filtering, transfers, pasting or PNG output. It does not prove the 50 ms H100 limit. A later benchmark must execute the actual sequential two-pass policy at batch one and report both calls and their intermediate transfers; the old single-forward benchmark is insufficient.

The hypothesized benefit is finer native texture inside the selected window. The main risks are that 448 inference can erase a tiny edit before selection; raw max-mass selection can prefer broad weak background over a tiny confident region; one window cannot cover separated edits; and pixels outside the window receive a coarser prediction than the 768 reference. Native crops also change object scale, context and BN input distributions relative to training, and hard replacement can create a seam. No claim of improvement follows from the FLOPs result.

The first experiment is one fixed policy on the same complete native stage2 validation, compared with its unchanged parent/reference policy. Log parent/state/manifest hashes, both resolutions, window/selector/tie/replace/classifier rules, selected thresholds, AIC/Dice/FPR and small-edit slices. Keep one exported winning policy and generate its final ZIP only after selection. Keep the crop, blending and selector fixed for this experiment; any subsequent hypothesis needs a separate declaration and training-validation evaluation. Reproducibility tests must cover native pixels, valid edge windows, deterministic ties, unchanged probabilities outside the window, exactly two model calls, and VAL/submission parity.
