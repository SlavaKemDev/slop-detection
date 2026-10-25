"""Re-run the last training step of the released stage2 model (soup_r480x, public AIC 0.8082) from its frozen donors.

The released A480 / B352 networks are uniform weight averages ("soups") of 7 short fine-tunes each. Every member starts
from one of four 448/384 donor pairs and is fine-tuned for one epoch of 12500 samples (1041 updates) at the deployed
resolution. This script repeats those 14 runs with the original arguments (scripts/slurm/stage2_transfer.sbatch +
the per-run EXTRA), averages them in the original order, selects the thresholds on the team stage2 validation split
(scripts/eval_roi.py, as for the release) and, given a test root, writes the submission. CUDA kernels are not
bit-deterministic, so retrained weights reproduce the recipe, not the released bytes.

python scripts/reproduce_r480x.py --data ROOT --artifacts ARTIFACT_ROOT --out OUT [--test-root TEST] [--gpus 0,1]
    [--check-only] [--fetch-nano] [--smoke]
ROOT holds the official data unchanged: stage1/train/{img,src,mask} (train_stage1.zip), stage2/train/{img,src,mask}
(the stage2 train archive) and nano/src (originals from nanobanana.zip; --fetch-nano downloads exactly the ones the
indexes use). ARTIFACT_ROOT/training_reproduction/{donors,inputs} are the files of the HF model repository.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import queue
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
# (run name of the A member, donor pair, hard-negative index, seed); the order is the soup order of the release
MEMBERS = [
    ("scA480_hn", "sc_hn", "final_index_hn.csv", 42),
    ("sc1A480_hn", "soup_big", "final_index_hn.csv", 42),
    ("xA480_scA", "sc", "final_index_hn.csv", 42),
    ("xA480_hn2", "sc_hn2", "final_index_hn2.csv", 42),
    ("xA480_b_s43", "soup_big", "final_index_hn.csv", 43),
    ("xA480_b_hn2", "soup_big", "final_index_hn2.csv", 44),
    ("xA480_s43", "sc_hn", "final_index_hn.csv", 43),
]
BRANCHES = {"A": (480, "A448", []), "B": (352, "B384", ["--native-crop"])}  # size, donor suffix, extra args
FILL_K = 0.0099  # metric-aware fill: an empty mask becomes the top 0.99% pixels (< the 1% false-alarm area)


def train_args(data: Path, index: Path, out: Path, run: str, donor: Path, size: int, seed: int, extra: list[str],
               samples: int, workers: int, eval_before: bool) -> list[str]:
    """The exact aic.train command line of the release members (sbatch defaults, then the run's overrides)."""
    return [
        sys.executable, "-m", "aic.train",
        "--data", str(data), "--mask-data", str(data), "--index", str(index),
        "--out", str(out / "runs" / run), "--log-dir", str(out / "logs" / run), "--run-name", run, "--no-auto-data",
        "--encoder", "tu-maxvit_tiny_tf_512.in1k", "--encoder-weights", "none", "--decoder", "unet",
        "--decoder-channels", "128", "64", "32", "16", "8", "--size", str(size), "--img-size", str(size),
        "--drop-path", "0.1", "--forensic-activation", "abs", "--no-decoder-attention", "--classifier-mode", "encoder",
        "--mask-evidence-fraction", "0.005", "--epochs", "1", "--batch-size", "12", "--lr", "1e-5",
        "--encoder-lr-scale", "1.0", "--weight-decay", "0.01", "--warmup-ratio", "0.05", "--lr-schedule", "constant",
        "--num-workers", str(workers), "--seed", str(seed), "--neg-fraction", "0.20", "--stage2-fraction", "1.0",
        "--fpr-neg-kinds", "src_neg,stage1_neg", "--small-boost", "0.0", "--input-unshuffle", "1",
        "--augmentation-size", "1024", "--cls-weight", "0.5", "--dice-weight", "1.0", "--bce-weight", "1.0",
        "--lovasz-weight", "0.5", "--aux-weight", "0.25", "--edge-weight", "0.2", "--positive-only-mask-loss",
        "--negative-area-weight", "0.1", "--negative-area-target", "0.005", "--boundary-radius", "2", "--soft-mask",
        "--ema-decay", "0.999", "--aug-preset", "mild_freq", "--channels-last", "--epoch-samples", str(samples),
        "--init-from", str(donor), "--init-relaxed", "--no-comet", "--scale-aug", "0.5", *extra,
        *(["--eval-before-train"] if eval_before else []),
    ]


def unpack_inputs(artifacts: Path, out: Path) -> Path:
    """training_reproduction/inputs/*.csv.gz -> OUT/inputs/*.csv (byte-identical to the indexes used in training)."""
    src, dst = artifacts / "training_reproduction/inputs", out / "inputs"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("final_index_hn.csv", "final_index_hn2.csv", "val_split.csv"):
        if not (dst / name).exists():
            with gzip.open(src / (name + ".gz"), "rb") as f, open(dst / name, "wb") as g:
                shutil.copyfileobj(f, g)
    return dst


def check_data(data: Path, inputs: Path) -> list[str]:
    """Every file the training sampler or the validation can touch must exist; returns the missing paths."""
    need = set()
    for name in ("final_index_hn.csv", "final_index_hn2.csv"):
        d = pd.read_csv(inputs / name, low_memory=False)
        d = d[(d["stage"] == "stage2") | (d["split"] != "train")]
        for col in ("chng_img_path", "orgl_img_path", "gt_path"):
            need |= set(d[col].dropna().astype(str))
    v = pd.read_csv(inputs / "val_split.csv")
    need |= set(v["img_path"].dropna().astype(str)) | set(v["mask_path"].dropna().astype(str))
    missing = sorted(p for p in need if not (data / p).exists())
    print(f"data check: {len(need)} files referenced, {len(missing)} missing", flush=True)
    if missing:
        print("first missing:", missing[:5], flush=True)
    return missing


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--artifacts", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--test-root", type=Path, default=None)
    p.add_argument("--gpus", default=None, help="comma-separated GPU ids, one member per GPU at a time (default: all)")
    p.add_argument("--workers", type=int, default=8, help="DataLoader workers per run")
    p.add_argument("--check-only", action="store_true", help="verify inputs and data files, no GPU")
    p.add_argument("--fetch-nano", action="store_true", help="download the missing nano/src originals by name")
    p.add_argument("--smoke", action="store_true",
                   help="wiring check: 2 updates of one member per branch, val/test subsets; NOT the release recipe")
    args = p.parse_args()
    data, artifacts, out = args.data.resolve(), args.artifacts.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = unpack_inputs(artifacts, out)
    donors = artifacts / "training_reproduction/donors"
    for _, donor, _, _ in MEMBERS:
        for suffix in ("A448", "B384"):
            assert (donors / f"{donor}_{suffix}.pth").is_file(), f"missing donor {donor}_{suffix}.pth"
    missing = check_data(data, inputs)
    nano = [Path(m).name for m in missing if m.startswith("nano/src/")]
    if nano and args.fetch_nano:
        names = out / "nano_names.txt"
        names.write_text("\n".join(nano))
        subprocess.run([sys.executable, str(CODE / "scripts/fetch_nano_src.py"), "--out", str(data), "--names",
                        str(names)], check=True)
        missing = check_data(data, inputs)
    if missing:
        raise SystemExit("data files are missing (see above); fix ROOT, or --fetch-nano for nano/src")
    if args.check_only:
        print("check-only: inputs, donors and data are complete", flush=True)
        return

    members = MEMBERS[:1] if args.smoke else MEMBERS
    jobs = []
    for branch, (size, suffix, extra) in BRANCHES.items():
        for name, donor, index, seed in members:
            run = name if branch == "A" else name.replace("A480", "B352")
            jobs.append((run, donors / f"{donor}_{suffix}.pth", inputs / index, size, seed, extra))
    import torch  # only now: --check-only must work without the ML stack
    gpus = args.gpus.split(",") if args.gpus else [str(i) for i in range(torch.cuda.device_count())]
    if not gpus:
        raise SystemExit("CUDA GPU required for training")
    free: queue.Queue[str] = queue.Queue()
    for g in gpus:
        free.put(g)

    def run_job(job):
        run, donor, index, size, seed, extra = job
        last = out / "runs" / run / "last.pth"
        if last.exists():
            print(f"{run}: done earlier, reused", flush=True)
            return last
        gpu = free.get()
        try:
            cmd = train_args(data, index, out, run, donor, size, seed, extra, 24 if args.smoke else 12500,
                             args.workers, not args.smoke)
            (out / "logs").mkdir(parents=True, exist_ok=True)
            print(f"{run}: training on GPU {gpu} from {donor.name}, seed {seed}, {index.name}", flush=True)
            with open(out / "logs" / f"{run}.log", "w") as log:
                subprocess.run(cmd, cwd=CODE, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        finally:
            free.put(gpu)
        (last.parent / "best.pth").unlink(missing_ok=True)  # deployment uses last.pth (EMA)
        subprocess.run([sys.executable, str(CODE / "scripts/strip_ckpt.py"), str(last)], check=True)
        return last

    with ThreadPoolExecutor(len(gpus)) as pool:
        lasts = list(pool.map(run_job, jobs))
    release = out / "release"
    release.mkdir(exist_ok=True)
    k = len(members)
    for branch, ckpts in (("A", lasts[:k]), ("B", lasts[k:])):
        subprocess.run([sys.executable, str(CODE / "scripts/soup.py"), "--out", str(release / f"{branch}.pth"),
                        *map(str, ckpts)], check=True)

    # thresholds on the team stage2 val split, exactly as for the release (eval_roi reads AIC_ROOT/data_stage2)
    ws = out / "eval_ws"
    (ws / "runs_omp/logs/s2_light2_lr1e4").mkdir(parents=True, exist_ok=True)
    if not (ws / "data_stage2").exists():
        (ws / "data_stage2").symlink_to(data, target_is_directory=True)
    val = pd.read_csv(inputs / "val_split.csv")
    if args.smoke:  # 4 edited frames per metric area bucket + 8 clean ones: every reported bucket is non-empty
        s2 = val[val.stage == "stage2"]
        pos = s2[s2.label == 1]
        bucket = pd.cut(pos.area_frac, [0, .01, .03, .08, 1.1], right=False)
        val = pd.concat([pos.groupby(bucket, observed=True).head(4), s2[s2.label == 0].head(8)])
    val.to_csv(ws / "runs_omp/logs/s2_light2_lr1e4/val_split.csv", index=False)
    policy = out / "policy"
    policy.mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(CODE / "scripts/eval_roi.py"), "--a", str(release / "A.pth"), "--b",
                    str(release / "B.pth"), "--out", str(policy / "r480x.json")], cwd=CODE,
                   env={**os.environ, "AIC_ROOT": str(ws), "CUDA_VISIBLE_DEVICES": gpus[0]}, check=True)
    summary = json.loads((policy / "r480x.json").read_text())
    summary["roi_gateA_nogate"]["fill_k"] = FILL_K
    (policy / "r480x_fill.json").write_text(json.dumps(summary, indent=2))
    result = {"members": [str(x) for x in lasts], "release": {b: str(release / f"{b}.pth") for b in "AB"},
              "policy": summary["roi_gateA_nogate"], "smoke": args.smoke}
    if args.test_root:
        test_csv = args.test_root / "test.csv"
        if args.smoke:
            sub = out / "smoke_test.csv"
            pd.read_csv(test_csv).head(20).to_csv(sub, index=False)
            test_csv = sub
        subprocess.run([sys.executable, "-m", "aic.predict_roi", "--policy-json", str(policy / "r480x_fill.json"),
                        "--policy", "roi_gateA_nogate", "--data", str(args.test_root), "--test-csv", str(test_csv),
                        "--out", str(out / "submission"), "--zip"], cwd=CODE,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus[0]}, check=True)
        result["submission"] = str(out / "submission.zip")
    (out / "reproduction.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
