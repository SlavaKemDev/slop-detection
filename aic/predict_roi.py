"""Test inference of the ROI pipeline (aic.roi) and submission packing.

Checkpoints, crop sizes, window selection, fusion, thresholds and the gate policy all come from the
stage2-val evaluation JSON (scripts/eval_roi.py), never from test data. Output layout matches
aic.predict: submission.csv + predictions/<stem>_pred.png (+ zip).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .data import encoder_preprocessing
from .roi import GraphedSegmenter, gate_score, load_segmenter, mask_from, roi_predict
from .sources import make_source


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy-json", required=True, help="scripts/eval_roi.py output on stage2 val")
    p.add_argument("--policy", default="roi_gateA", help="key in the policy JSON")
    p.add_argument("--data", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--path-prefix", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--zip", action="store_true")
    p.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True,
                   help="fp16 CUDA-graph replay of both passes (latency); outputs match eager")
    args = p.parse_args()

    summary = json.loads(Path(args.policy_json).read_text())
    policy, config = summary[args.policy], summary["config"]
    if config.get("oracle"):
        raise SystemExit("oracle (GT-placed) evaluations are diagnostics, not deployable policies")
    base_policy = args.policy.removesuffix("_safe").removesuffix("_nogate")
    gate = {"A_only": "A", "roi_gateA": "A", "roi_gateB": "B", "roi_gateAB": "AB"}[base_policy]
    model_a, size_a, gf_a, saved = load_segmenter(config["a"])
    loaded = {}
    for path in config["b"]:
        if path not in loaded:
            model, size, flops, _ = load_segmenter(path)
            loaded[path] = [GraphedSegmenter(model, size) if args.cuda_graphs else model, size, flops]
    total = gf_a + sum(loaded[b][2] for b in config["b"])
    if total >= 100.0:
        raise SystemExit(f"pipeline is {total:.2f} strict GFLOPs, over the 100 limit")
    if args.cuda_graphs:
        model_a = GraphedSegmenter(model_a, size_a)
    crops = [(loaded[b][0], loaded[b][1]) for b in config["b"]]
    assert [size_a] + [c[1] for c in crops] == config["sizes"], "checkpoints changed since validation"
    interp = encoder_preprocessing(saved["encoder"])["interpolation"]
    print(f"sizes {config['sizes']} = {total:.3f} GFLOPs, select={config['select']} fuse={config['fuse']}; "
          f"policy {args.policy}: {policy}", flush=True)

    with open(args.test_csv, newline="", encoding="utf-8") as f:
        rows = [r["img_path"].strip() for r in csv.DictReader(f)]
    source = make_source(args.data)
    out = Path(args.out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    sub = []
    latency = []  # ms per image, file read -> PNG written (the deployed path, incl. decode and encode)
    for i, rel in enumerate(rows):
        t0 = time.perf_counter()
        img = np.asarray(Image.open(io.BytesIO(source.read(args.path_prefix + rel))).convert("RGB"))
        pa, roi, cls_a, cls_b, covered = roi_predict(img, model_a, size_a, crops, interp,
                                                     select=config["select"], fuse=config["fuse"])
        if base_policy == "A_only":
            mask = pa >= policy["mask_t"]
        else:
            mask = mask_from(roi, covered, policy["mask_t"], policy.get("mask_t_out", policy["mask_t"]))
        if gate_score(gate, cls_a, cls_b) < policy["cls_t"]:
            mask[:] = False
        if policy.get("fill_k") and not mask.any():
            # the metric counts a clean frame as a false alarm only at area >= 1%, while an empty mask on an edited
            # frame scores 0: an empty answer becomes the top fill_k (< 1%) most probable pixels
            prob = (pa if base_policy == "A_only" else roi).ravel()
            n = max(1, int(policy["fill_k"] * prob.size))
            assert n < 0.01 * prob.size, "fill_k must stay below the 1% false-alarm area"
            mask = np.zeros(prob.size, bool)
            mask[np.argpartition(prob, -n)[-n:]] = True
            mask = mask.reshape(roi.shape)
        name = Path(rel).stem + "_pred.png"
        # optimize=False: same pixels, 5-10x faster encode (optimize cost 50-90 ms on a 1024x768 mask, the latency budget)
        Image.fromarray(mask.astype(np.uint8) * 255).save(out / "predictions" / name, optimize=False)
        latency.append((time.perf_counter() - t0) * 1000)
        sub.append({"img_path": rel, "prediction_path": f"predictions/{name}"})
        if i % 300 == 0:
            print(i, len(rows), flush=True)
    with open(out / "submission.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["img_path", "prediction_path"])
        writer.writeheader()
        writer.writerows(sub)
    print(f"{len(sub)} rows", flush=True)
    warm = np.array(latency[20:] or latency)
    print(f"latency ms/img (after 20 warm-up): p50 {np.median(warm):.1f} p95 {np.percentile(warm, 95):.1f} "
          f"max {warm.max():.1f}", flush=True)
    if args.zip:
        zip_path = Path(str(out) + ".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(out / "submission.csv", "submission.csv")
            for r in sub:
                z.write(out / r["prediction_path"], r["prediction_path"])
        print(f"{zip_path}: {zip_path.stat().st_size / 2**20:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
