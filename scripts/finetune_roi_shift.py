"""Verify immutable soup inputs, record data contents, then run the committed B384 recipe."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_sha(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}: {actual} != {expected}")
    return actual


def cli_arguments(config):
    result = []
    for key, value in config.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                result.append(flag)
            elif key == "comet":
                result.append("--no-comet")
            else:
                raise ValueError(f"unsupported false recipe flag: {key}")
        elif isinstance(value, list):
            result.extend([flag, *map(str, value)])
        elif value is not None:
            result.extend([flag, str(value)])
    return result


def locate(relative, roots):
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"unsafe dataset path: {relative}")
    if any(part.startswith("test_stage") or part in ("test", "test.csv") for part in Path(relative).parts):
        raise ValueError(f"test input forbidden: {relative}")
    for root in roots:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="/scratch/ws/aaturevich-aic")
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.run or Path(args.run).name != args.run or args.run in (".", ".."):
        parser.error("--run must be a single directory name")
    workspace = Path(args.workspace).resolve()
    output = workspace / "runs_shift" / args.run
    source = ROOT / "configs/roi_shift"
    metadata = json.loads((source / "dataset_manifest.json").read_text())
    config = json.loads((source / "train.json").read_text())
    for command in (["git", "diff", "--exit-code"], ["git", "diff", "--cached", "--exit-code"]):
        subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    # Ignore unrelated packages in the shared venv, but check every numerical/data dependency.
    runtime = json.loads((source / "runtime_versions.json").read_text())
    versions = {name: importlib.metadata.version(name) for name in runtime["packages"]}
    if versions != runtime["packages"] or platform.python_version() != runtime["python"]:
        raise ValueError(f"runtime differs from frozen environment: Python {platform.python_version()}, {versions}")
    import torch
    gpu = torch.cuda.get_device_properties(0)
    hardware = {"gpu": gpu.name, "memory_bytes": gpu.total_memory,
                "capability": [gpu.major, gpu.minor], "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "driver": sorted(set(subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    text=True).splitlines()))}
    a = workspace / "runs_omp/soup_sel/A.pth"
    b = workspace / "runs_omp/soup_sel/B.pth"
    checked_sha(a, "59a95cf2e297cba62fd9ecede304c1c6fafee578e7a1bc27ac3a20efa2895300")
    checked_sha(b, "11fdbf83071234897bac924a66d8dcb6f0b98022f4c7df9a19d7265392f76e7b")
    if output.exists() and not args.resume:
        raise FileExistsError(f"refusing to overwrite run: {output}")
    if args.resume and not (output / "last.pth").is_file():
        raise FileNotFoundError(output / "last.pth")
    output.mkdir(parents=True, exist_ok=args.resume)
    frozen = metadata["frozen_index_original"]
    packed = source / frozen["path"]
    checked_sha(packed, frozen["gzip_sha256"])
    raw = gzip.decompress(packed.read_bytes())
    if hashlib.sha256(raw).hexdigest() != frozen["sha256"]:
        raise ValueError("frozen index decompression changed its SHA256")
    index_file = output / "index.csv"
    index_file.write_bytes(raw)
    from aic.index import build_index
    index = build_index(index_file, seed=config["seed"])
    splits = {name: index[index["split"] == name].reset_index(drop=True) for name in ("train", "val")}
    if set(splits["train"]["group"]) & set(splits["val"]["group"]):
        raise ValueError("train/val groups overlap")
    for name, table in splits.items():
        content = table.to_csv(index=False).encode()
        actual = hashlib.sha256(content).hexdigest()
        if actual != metadata[f"expanded_{name}_sha256"]:
            raise ValueError(f"{name} split differs from the donor: {actual}")
        (output / f"{name}_split.csv").write_bytes(content)
    image_roots = [workspace / "data_native", workspace / "data_stage2"]
    mask_roots = [workspace / "data", workspace / "data_stage2"]
    files = set()
    for table in splits.values():
        for row in table.itertuples(index=False):
            files.add(locate(row.img_path, image_roots))
            if isinstance(row.mask_path, str):
                files.add(locate(row.mask_path, mask_roots))
    ordered = sorted(files)
    def record(path):
        return {"path": str(path.relative_to(workspace)), "bytes": path.stat().st_size, "sha256": sha256(path)}
    data_hashes = output / "data_files.jsonl"
    temporary = output / "data_files.jsonl.tmp"
    with temporary.open("w") as stream, ThreadPoolExecutor(max_workers=8) as pool:
        for i, entry in enumerate(pool.map(record, ordered), 1):
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
            if i % 10000 == 0:
                print(f"Data content SHA256: {i}/{len(ordered)}", flush=True)
    data_sha = sha256(temporary)
    if args.resume:
        old = json.loads((output / "reproducibility.json").read_text())
        if (old["data_files_sha256"] != data_sha or old["code_commit"] != commit
                or old["hardware"] != hardware):
            raise ValueError("resume requires identical dataset contents, code commit and GPU runtime")
    temporary.replace(data_hashes)
    manifest = {"code_commit": commit, "index_sha256": frozen["sha256"],
                "data_files_sha256": data_sha, "data_files": len(ordered),
                "parent_b_sha256": sha256(b), "frozen_a_sha256": sha256(a),
                "runtime": runtime, "hardware": hardware, "recipe": config,
                "parent_nano_overlap_groups": metadata["parent_nano_overlap_groups"],
                "resume_contract": "epoch boundaries, identical runtime and V100 hardware"}
    manifest_path = output / "reproducibility.json"
    if not args.resume:
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (output / "pip-freeze.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
        (output / "hardware.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        for filename in ("parent_config.json", "dataset_manifest.json", "base_policy.json", "train.json"):
            (output / filename).write_bytes((source / filename).read_bytes())
    command = [sys.executable, "-m", "aic.train", *cli_arguments(config),
               "--data", "multi:" + ",".join(map(str, image_roots)),
               "--mask-data", "multi:" + ",".join(map(str, mask_roots)),
               "--index", str(index_file), "--out", str(output), "--log-dir", str(output),
               "--run-name", args.run, "--roi-validation-a", str(a)]
    command += (["--resume", str(output / "last.pth")] if args.resume else
                ["--init-from", str(b), "--init-relaxed", "--eval-before-train"])
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    print(f"Verified donor train={len(splits['train'])}, val={len(splits['val'])}; Git {commit}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
