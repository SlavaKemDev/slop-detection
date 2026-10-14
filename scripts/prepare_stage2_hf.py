"""Unpack the verified stage2 ZIPs into an HF Dataset repository.

Run on the agreed remote CPU host with huggingface-hub>=2.2, datasets and HF auth.
Downloads about 16.4 GB; requires space for archives and extracted files.
Images and masks are copied without decoding or recompression.
"""

import argparse
import csv
import hashlib
import json
import shutil
import stat
import subprocess
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile


PUBLIC_LINKS = {
    "train_stage2.zip": "https://disk.360.yandex.ru/d/Uyl9N9aiqnJmrA",
    "test_stage2.zip": "https://disk.360.yandex.ru/d/Z5iouXhCNlKKww",
}
YANDEX_PUBLIC_DOWNLOAD = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
ARCHIVES = {
    "train_stage2.zip": "71210f75a65ab25ee4c4702ec080f4513c0a10bad935036baedab9de1374f800",
    "test_stage2.zip": "ac7bb9d8e44a2c4305a3ac326e497e45fb7218c434f0cdfd4c8a4a701203c225",
}
MARKER = "<!-- aic2026-stage2-unpacked -->"


def download(name, destination):
    digest = hashlib.sha256()
    temporary = destination.with_suffix(".zip.part")
    source_path = destination if destination.exists() else temporary
    if not destination.exists():
        print(f"Downloading original {name} from Yandex Disk", flush=True)
        query = urlencode({"public_key": PUBLIC_LINKS[name]})
        with urlopen(f"{YANDEX_PUBLIC_DOWNLOAD}?{query}", timeout=30) as response:
            href = json.load(response)["href"]
        if not isinstance(href, str) or not href.startswith("https://"):
            raise ValueError("Invalid download URL returned by Yandex Disk")
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "5", "--retry-all-errors",
            "--continue-at", "-", "--connect-timeout", "30", "--output", temporary, href,
        ], check=True)
    with source_path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVES[name]:
        raise ValueError(f"SHA256 mismatch: {name}")
    if source_path == temporary:
        temporary.replace(destination)
    print(f"SHA256 verified: {name}", flush=True)


def repository_path(filename):
    path = PurePosixPath(filename)
    if path.parts[:3] == ("stage2", "train", "img"):
        prefix = hashlib.sha256(path.name.encode()).hexdigest()[:2]
        return f"train/images/{prefix}/{path.name}"
    if path.parts[:3] == ("stage2", "train", "src"):
        return f"train/originals/{path.name}"
    if path.parts[:3] == ("stage2", "train", "mask"):
        return f"train/masks/{path.name}"
    if path.parts[:2] == ("test_stage2", "test_stage2_img"):
        return f"test/images/{path.name}"
    tables = {
        "stage2/train.csv": "train/train.csv",
        "test_stage2/test.csv": "test/test.csv",
        "test_stage2/submission.csv": "test/submission.csv",
    }
    if filename not in tables:
        raise ValueError(f"Unexpected archive path: {filename}")
    return tables[filename]


def prepare_archive(archive_path, output):
    """Extract files, shard train images and retain the competition test paths."""
    with ZipFile(archive_path) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        mapping = {}
        for item in files:
            path = PurePosixPath(item.filename)
            if (
                path.is_absolute()
                or not path.parts
                or ".." in path.parts
                or "\\" in item.filename
                or path.parts[0] not in {"stage2", "test_stage2"}
                or stat.S_ISLNK(item.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe ZIP path: {item.filename}")
            if item.filename in mapping:
                raise ValueError(f"Duplicate ZIP path: {item.filename}")
            mapping[item.filename] = repository_path(item.filename)
        folders = Counter(str(PurePosixPath(path).parent) for path in mapping.values())
        if any(count >= 10000 for count in folders.values()):
            raise ValueError("HF directory limit exceeded")
        required = sum(item.file_size for item in files)
        output.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output).free < required + 1024**3:
            raise OSError("Not enough disk space for extraction and upload overhead")
        for index, item in enumerate(files, 1):
            target = output / mapping[item.filename]
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".part")
            with archive.open(item) as source, temporary.open("wb") as destination:
                shutil.copyfileobj(source, destination, 8 * 1024 * 1024)
            if temporary.stat().st_size != item.file_size:
                raise ValueError(f"Incomplete extraction: {item.filename}")
            temporary.replace(target)
            if index % 1000 == 0:
                print(f"Extracted {index}/{len(files)} files", flush=True)

    train_csv = output / "train/train.csv"
    if "stage2/train.csv" in mapping:
        with train_csv.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            if fields != ["orgl_img_path", "chng_img_path", "gt_path"]:
                raise ValueError("Unexpected train.csv columns")
            rows = list(reader)
        for row in rows:
            for field in fields:
                original = row[field]
                if not original and field == "orgl_img_path":
                    continue
                if original not in mapping:
                    raise ValueError(f"Missing file referenced by train.csv: {original}")
                row[field] = mapping[original]
        with train_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    test_csv = output / "test/test.csv"
    if "test_stage2/test.csv" in mapping:
        with test_csv.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["img_path"]:
                raise ValueError("Unexpected test.csv columns")
            images = [row["img_path"] for row in reader]
        names = [PurePosixPath(path).stem for path in images]
        if len(set(images)) != len(images) or len(set(names)) != len(names):
            raise ValueError("Duplicate test paths or prediction filenames")
        for image in images:
            if f"test_stage2/{image}" not in mapping:
                raise ValueError(f"Missing test image: {image}")
        template = output / "test/submission.csv"
        with template.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["img_path", "prediction_path"]:
                raise ValueError("Unexpected submission.csv columns")
            rows = list(reader)
        if [row["img_path"] for row in rows] != images:
            raise ValueError("submission.csv does not follow test.csv")
        predictions = [row["prediction_path"] for row in rows]
        if not all(predictions) or len(set(predictions)) != len(predictions):
            raise ValueError("Empty or duplicate prediction paths in submission.csv")


def write_split_metadata(output, repo_id):
    from datasets import Dataset, Features, Image, Value

    features = Features({
        "image": Image(), "mask": Image(), "original_image": Image(),
        "img_path": Value("string"),
    })

    def image(path):
        return {"path": f"hf://datasets/{repo_id}/{path}", "bytes": None} if path else None

    with (output / "train/train.csv").open(newline="", encoding="utf-8-sig") as stream:
        train = [{
            "image": image(row["chng_img_path"]), "mask": image(row["gt_path"]),
            "original_image": image(row["orgl_img_path"]), "img_path": row["chng_img_path"],
        } for row in csv.DictReader(stream)]
    with (output / "test/test.csv").open(newline="", encoding="utf-8-sig") as stream:
        test = [{
            "image": image(f"test/images/{PurePosixPath(row['img_path']).name}"),
            "mask": None, "original_image": None, "img_path": row["img_path"],
        } for row in csv.DictReader(stream)]
    for split, rows in [("train", train), ("test", test)]:
        # Avoid automatic size probes for remote image references.
        Dataset.from_list(rows, features=features).to_parquet(output / split / "metadata.parquet", batch_size=1000)


def dataset_card(repo_id):
    return (
        "---\ntask_categories:\n- image-segmentation\nconfigs:\n- config_name: default\n"
        "  data_files:\n  - split: train\n    path: train/metadata.parquet\n"
        "  - split: test\n    path: test/metadata.parquet\n---\n\n"
        f"{MARKER}\n\n# Digital Detective AIC 2026 — stage2\n\n"
        "Standard train/test splits with individual image and mask files.\n\n"
        "```python\nfrom datasets import load_dataset\n\n"
        "# Authenticate to this private repository first.\n"
        f'train = load_dataset("{repo_id}", split="train")\n'
        f'test = load_dataset("{repo_id}", split="test")\n'
        "```\n\n"
        "Use `streaming=True` to read examples incrementally. Image columns reference the individual files; "
        "the Parquet files contain metadata, not embedded image bytes.\n\n"
        "Columns: `image`, `mask`, `original_image`, `img_path`. Train has 21,275 rows. "
        "Test has 1,890 rows; `mask` and `original_image` are null because labels are not provided. "
        "Test `img_path` preserves the original competition identifier for submissions.\n\n"
        "Files: `train/images/`, `train/originals/`, `train/masks/`, `test/images/`. "
        "Train images use 256 subfolders. `train/train.csv` points to the new paths. "
        "`test/test.csv` and `test/submission.csv` preserve the original bytes and identifiers.\n\n"
        f"Original train archive: {PUBLIC_LINKS['train_stage2.zip']}\n\n"
        f"Original test archive: {PUBLIC_LINKS['test_stage2.zip']}\n\n"
        "Downloaded directly through the public Yandex Disk API. Archive SHA256 values match "
        "the owner's originals. Image and mask bytes are unchanged.\n\n"
        "Test is for final inference only; it must not provide any training or threshold-selection signal.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--public", action="store_true", help="Make public after verification")
    args = parser.parse_args()
    installed = tuple(int(part) for part in version("huggingface-hub").split(".")[:2])
    if installed < (2, 2):
        raise RuntimeError("Use huggingface-hub>=2.2 in the remote runner; keep the ML environment unchanged")
    version("datasets")  # Fail before downloading if the preparation dependency is missing.
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    if api.repo_exists(args.repo_id, repo_type="dataset"):
        existing = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
        if existing - {".gitattributes"}:
            if "README.md" not in existing:
                raise ValueError("Destination is not an empty or previously prepared stage2 repository")
            card = Path(hf_hub_download(args.repo_id, "README.md", repo_type="dataset")).read_text()
            if MARKER not in card:
                raise ValueError("Refusing to overwrite an unrelated Dataset repository")
    else:
        api.create_repo(args.repo_id, repo_type="dataset", private=True)
    # The marker permits resuming our upload after an interrupted first commit.
    api.upload_file(
        repo_id=args.repo_id, repo_type="dataset", path_in_repo="README.md",
        path_or_fileobj=(MARKER + "\n\n# Stage2 upload in progress\n").encode(),
    )

    archive_directory = Path("archives")
    archive_directory.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aic-stage2-") as directory:
        work = Path(directory)
        output = work / "dataset"
        output.mkdir()
        for name in ARCHIVES:
            archive = archive_directory / name
            download(name, archive)
            prepare_archive(archive, output)
        write_split_metadata(output, args.repo_id)
        (output / "README.md").write_text(dataset_card(args.repo_id))
        print(f"Uploading files to {args.repo_id}", flush=True)
        api.upload_folder(repo_id=args.repo_id, repo_type="dataset", folder_path=output)
        expected = {
            path.relative_to(output).as_posix(): path.stat().st_size
            for path in output.rglob("*") if path.is_file()
        }
        remote = {
            item.path: item.size for item in api.list_repo_tree(
                args.repo_id, repo_type="dataset", recursive=True
            ) if hasattr(item, "size")
        }
        mismatches = [path for path, size in expected.items() if remote.get(path) != size]
        if mismatches:
            raise ValueError(f"Remote verification failed for {len(mismatches)} files")
        if args.public:
            api.update_repo_settings(args.repo_id, repo_type="dataset", private=False)
        print(f"Verified {len(expected)} files: https://huggingface.co/datasets/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
