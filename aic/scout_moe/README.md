# slava-moe-v7-scout

The v7 pipeline is deliberately split into independent components:

```text
<run_root>/
  splits/                     canonical group-disjoint split manifests
  init/expert.pth             expert 0 extracted once from the v6 checkpoint
  scout/{best,last}.pth       EfficientNet-B3/U-Net scout only
  manifests/{train,calibration,holdout}.csv
  experts/generalist/{best,last}.pth
  experts/small/{best,last}.pth
```

No checkpoint contains the scout and both heavy experts together. The deployed
path is the scout plus exactly one expert; its strict cost is 97.45 GFLOPs.

## Training order

1. `budget` verifies strict FLOPs without reading data or checkpoints.
2. `extract` copies only `experts.0.*` from the v6 source checkpoint.
3. `scout` trains the 320px EfficientNet-B3 U-Net segmentation scout. Its
   route head initially uses the mask-area proxy (`positive && area < 3%`).
4. `routes` exports deterministic, unaugmented probabilities for all canonical
   splits. A threshold is derived once from unlabelled train probabilities and
   clamped to keep at least 5% traffic available to each expert; that frozen
   threshold is recorded in `manifests/routing.json` and reused elsewhere.
   Unreadable images are excluded from the route manifest and recorded in a
   split-specific `manifests/skipped_*.csv`; expert datasets are aligned to the
   remaining manifest rows, so placeholders are never trained on.
5. `generalist` and `small` independently fine-tune the same extracted expert.
   They can run in parallel. Both keep all negatives and at least 25% overlap;
   the small expert additionally oversamples small masks.

Every stage is selected through the same YAML:

```bash
python -m aic.scout_moe.launch \
  --config configs/slava_moe_v7/pipeline_hse.yaml \
  --stage budget
```

The HSE dependency graph is submitted with:

```bash
ssh hse-hpc
cd /scratch/ws/aaturevich-aic/slop-detection
bash scripts/slurm/slava_moe_v7/submit.sh
```

If scout and expert extraction have already completed, restart only route
export and its two dependent expert jobs with:

```bash
bash scripts/slurm/slava_moe_v7/submit_downstream.sh
```

Compute jobs are offline. The EfficientNet-B3 ImageNet weights must therefore
already be present in the cluster user's torch cache before submitting the scout
job. `scout.sbatch` checks the exact cached checkpoint path before starting
Python, so a compute node fails immediately instead of attempting a download.

The initial scout route is intentionally only a bootstrap. After the two
experts are trained, their counterfactual OOF utilities should replace the area
proxy in a subsequent utility-head refinement; calibration/holdout must not be
used for gradient updates.
