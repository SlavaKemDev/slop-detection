"""Prepare a fixed stage1+stage2 train manifest without reading contest test data.

Metadata only by default. ``--download --limit-per-stage 24`` fetches a bounded
smoke set; an unlimited download requires ``--allow-full-download`` on a server.
Stage1 ZIP members are fetched with HTTP ranges, never the whole remote ZIP.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import stat
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_download
from PIL import Image
from urllib3.exceptions import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.index import _DisjointSet
from scripts.prepare_stage2_hf import repository_path

STAGE1_URL = "https://huggingface.co/datasets/QwertyNice/Digital_Detective_AIC2026/resolve/main/train_stage1.zip"
STAGE2_REPO = "SlavaKemDev/slop-detection"
STAGE2_CSV_SHA256 = "b3d1dd39bd28e69c5e700bcd96d108d8509b4fe046ead1f7544ef35a803963ef"


class HTTPRangeFile(io.RawIOBase):
    """Seekable remote ZIP; reject a server that ignores the range request."""

    def __init__(self, url: str):
        self.url = url
        self.position = 0
        self.session = requests.Session()
        with self.session.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=90) as response:
            self._check(response)
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        self.downloaded = 0

    @staticmethod
    def _check(response):
        if response.status_code != 206 or "Content-Range" not in response.headers:
            raise RuntimeError(f"HTTP ranges required; received {response.status_code}")

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (self.position if whence == 1 else self.size) + offset
        if self.position < 0:
            raise ValueError("negative seek")
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if not size:
            return b""
        if size > 64 * 1024 * 1024:
            raise ValueError("refusing a range above 64 MiB")
        start = self.position
        for attempt in range(3):
            try:
                with self.session.get(self.url, headers={"Range": f"bytes={start}-{start + size - 1}"},
                                      stream=True, timeout=45) as response:
                    self._check(response)
                    if response.headers["Content-Range"] != f"bytes {start}-{start + size - 1}/{self.size}":
                        raise IOError("HTTP range offset mismatch")
                    data = response.raw.read(size)
                    if len(data) != size:
                        raise IOError(f"incomplete HTTP range: {len(data)} != {size}")
                break
            except (requests.RequestException, IOError, HTTPError) as exc:
                if attempt == 2:
                    raise exc
        self.position += size
        self.downloaded += size
        return data


def canonical_id(value: str) -> str:
    stem = Path(value).stem
    stem = re.sub(r"^[0-9a-f]{8,64}_", "", stem, flags=re.I)
    # COCO ids are preserved across stage1/stage2, including different edit suffixes.
    coco = re.match(r"(?:coco_(?:(?:train|val)\d+_)?)?(\d+)(?:_|$)", stem, flags=re.I)
    if coco:
        return "coco:" + str(int(coco.group(1)))
    stem = re.sub(r"^raise_", "", stem, flags=re.I)
    if re.match(r"^r[a-z0-9]+_Q\d+", stem):
        return "raise:" + stem.split("_Q", 1)[0]
    for suffix in ("_orig", "_mask", "_inpainted", "_small", "_medium", "_large"):
        stem = stem.split(suffix)[0]
    return stem


def grouped_table(tables: dict[str, pd.DataFrame], seed: int = 42, val_ratio: float = 0.08) -> pd.DataFrame:
    """Assign folds from the full metadata, before any bounded row selection."""
    rows = pd.concat([table.assign(stage=stage) for stage, table in tables.items()], ignore_index=True).fillna("")
    ds = _DisjointSet()
    for i, row in enumerate(rows.itertuples(index=False)):
        key = f"row:{i}"
        image_id = canonical_id(row.chng_img_path)
        ds.union(key, "base:" + image_id)
        if row.orgl_img_path:
            ds.union(key, "base:" + canonical_id(row.orgl_img_path))
        if row.gt_path:
            ds.union(key, f"mask:{row.stage}:{Path(row.gt_path).name}")
    components: dict[str, list[str]] = {}
    for i, row in enumerate(rows.itertuples(index=False)):
        root = ds.find(f"row:{i}")
        components.setdefault(root, []).append("base:" + canonical_id(row.orgl_img_path or row.chng_img_path))
    names = {root: min(ids) for root, ids in components.items()}
    rows["group"] = [names[ds.find(f"row:{i}")] for i in range(len(rows))]
    rows["split"] = ["val" if int(hashlib.sha256(f"{seed}:{g}".encode()).hexdigest()[:16], 16)
                     / 2**64 < val_ratio else "train" for g in rows["group"]]
    return rows


def safe_relative(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe dataset path: {value}")
    return path.as_posix()


def stage2_archive_metadata(archive: zipfile.ZipFile) -> tuple[bytes, dict[str, str]]:
    """Reproduce the pinned HF train CSV using the existing archive mapping."""
    mapping = {}
    for item in archive.infolist():
        if item.is_dir():
            continue
        path = PurePosixPath(safe_relative(item.filename))
        if (path.parts[:2] != ("stage2", "train") and item.filename != "stage2/train.csv") or stat.S_ISLNK(item.external_attr >> 16):
            raise ValueError(f"Expected stage2 train archive member: {item.filename}")
        if item.filename in mapping:
            raise ValueError(f"Duplicate ZIP member: {item.filename}")
        mapping[item.filename] = repository_path(item.filename)
    reader = csv.DictReader(io.StringIO(archive.read("stage2/train.csv").decode("utf-8-sig"), newline=""))
    fields = ["orgl_img_path", "chng_img_path", "gt_path"]
    if reader.fieldnames != fields:
        raise ValueError("Unexpected stage2 train.csv columns")
    rows = list(reader)
    for row in rows:
        for field in fields:
            if not row[field] and field == "orgl_img_path":
                continue
            if row[field] not in mapping:
                raise ValueError(f"Missing train.csv archive member: {row[field]}")
            row[field] = mapping[row[field]]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    metadata = stream.getvalue().encode("utf-8")
    if hashlib.sha256(metadata).hexdigest() != STAGE2_CSV_SHA256:
        raise ValueError("Archive train CSV differs from the pinned stage2 metadata")
    inverse = {target: original for original, target in mapping.items()}
    if len(inverse) != len(mapping):
        raise ValueError("Archive members collide after HF path mapping")
    return metadata, inverse


def extract_stage2_files(archive: zipfile.ZipFile, mapping: dict[str, str], paths: list[str], out: Path):
    for i, path in enumerate(paths, 1):
        item = archive.getinfo(mapping[path])
        destination = out / path
        if not destination.exists() or destination.stat().st_size != item.file_size:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".part")
            temporary.write_bytes(archive.read(item))
            temporary.replace(destination)
        if i % 1000 == 0:
            print(f"stage2 archive files {i}/{len(paths)}", flush=True)


def source_family(path: str, stage: str) -> str:
    for family in ("flux1filldev", "flux1dev"):
        if family in path:
            return family
    if "_ps_" in path:
        return "ps"
    for family in ("powerpaint", "hdpainter", "inpaintanything", "removeanything", "brushnet"):
        if "_" + family + "_" in path:
            return family
    return stage


def mask_info(raw: bytes, count_values: bool = True) -> dict:
    with Image.open(io.BytesIO(raw)) as image:
        mask = np.asarray(image)
    if mask.ndim == 3:
        mask = mask[..., 0]
    info = {"area_frac": float((mask > 128).mean()), "width": mask.shape[1], "height": mask.shape[0]}
    if count_values:
        info["mask_values"] = len(np.unique(mask))
    return info


def make_manifest(rows: pd.DataFrame, areas: dict[str, float], bad_originals: set[str] | None = None) -> pd.DataFrame:
    """Keep originals with their edits' fold and only once per physical path."""
    edits = pd.DataFrame({
        "img_path": rows["chng_img_path"], "mask_path": rows["gt_path"],
        "label": [int(areas[m] > 0) if m in areas else -1 for m in rows["gt_path"]],
        "group": rows["group"], "split": rows["split"], "kind": "edit",
        "recompress": 0, "area_frac": [areas.get(m, np.nan) for m in rows["gt_path"]],
        "source": [source_family(p, s) for p, s in zip(rows["chng_img_path"], rows["stage"])],
        "stage": rows["stage"],
    })
    edits["kind"] = [f"{s}_{'unknown' if label < 0 else 'pos' if label else 'neg'}"
                     for s, label in zip(edits["stage"], edits["label"])]
    originals = rows[rows["orgl_img_path"].ne("")].drop_duplicates("orgl_img_path")
    originals = originals[~originals["orgl_img_path"].isin(bad_originals or ())]
    negatives = pd.DataFrame({"img_path": originals["orgl_img_path"], "mask_path": "", "label": 0,
                              "group": originals["group"], "split": originals["split"], "kind": "src_neg",
                              "recompress": [100 if s == "stage1" else 0 for s in originals["stage"]],
                              "area_frac": 0.0, "source": originals["stage"],
                              "stage": originals["stage"]})
    result = pd.concat([edits, negatives], ignore_index=True)
    if result.groupby("group")["split"].nunique().max() > 1:
        raise AssertionError("group leakage")
    return result


def audit_original_duplicates(rows: pd.DataFrame, out: Path, bad_originals: set[str] | None = None) -> int:
    """Fail if an exact RGB duplicate crosses the fixed folds."""
    hashes = []
    unreadable = []
    for row in rows[rows["orgl_img_path"].ne("")].drop_duplicates("orgl_img_path").itertuples(index=False):
        path = out / row.orgl_img_path
        try:
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("RGB"))
        except OSError as exc:
            if bad_originals is None or not path.is_file():
                raise
            bad_originals.add(row.orgl_img_path)
            unreadable.append({"img_path": row.orgl_img_path, "stage": row.stage, "split": row.split,
                               "group": row.group, "error": str(exc)})
            continue
        digest = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()
        hashes.append({"img_path": row.orgl_img_path, "group": row.group, "split": row.split, "pixel_sha256": digest})
    table = pd.DataFrame(hashes, columns=["img_path", "group", "split", "pixel_sha256"])
    table.to_csv(out / "original_hashes.csv", index=False)
    pd.DataFrame(unreadable, columns=["img_path", "stage", "split", "group", "error"]).to_csv(
        out / "unreadable_originals.csv", index=False)
    if table.groupby("pixel_sha256")["split"].nunique().max() > 1:
        raise ValueError("exact original RGB duplicate crosses folds; fix canonical linkage before training")
    return int(table["pixel_sha256"].duplicated().sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage1", default=STAGE1_URL, help="local train ZIP or range-readable HTTPS URL")
    parser.add_argument("--stage2-repo", default=STAGE2_REPO)
    parser.add_argument("--stage2-revision", default="80cb4c8f33b645e9230e7cfe706b7a1823338b4a")
    parser.add_argument("--stage2-csv", help="existing HF train/train.csv, avoiding metadata download")
    parser.add_argument("--stage2-archive", help="verified local train_stage2.zip; avoid HF per-file requests")
    parser.add_argument("--limit-per-stage", type=int)
    parser.add_argument("--stage1-train-limit", type=int)
    parser.add_argument("--stage1-val-limit", type=int)
    parser.add_argument("--stage1-val-neg-limit", type=int, default=256,
                        help="extra official negatives when limiting stage1 validation from a local ZIP")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--allow-full-download", action="store_true", help="server only; explicit unlimited download")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.08)
    args = parser.parse_args()
    if args.download and args.limit_per_stage is None and not args.allow_full_download:
        parser.error("unlimited download requires --allow-full-download on the agreed server")
    if args.limit_per_stage is not None and args.limit_per_stage < 1:
        parser.error("--limit-per-stage must be positive")
    if any(limit is not None and limit < 1 for limit in (args.stage1_train_limit, args.stage1_val_limit, args.stage1_val_neg_limit)):
        parser.error("stage1 row limits must be positive")
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio must lie between 0 and 1")
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    archive_file = HTTPRangeFile(args.stage1) if args.stage1.startswith("https://") else args.stage1
    archive = zipfile.ZipFile(archive_file)
    names = set(archive.namelist())
    csv_name = next(n for n in names if n.endswith("stage1/train.csv"))
    stage1_metadata = archive.read(csv_name)
    tables = {"stage1": pd.read_csv(io.BytesIO(stage1_metadata), dtype=str).fillna("")}
    stage2_archive = zipfile.ZipFile(args.stage2_archive) if args.stage2_archive else None
    if stage2_archive:
        stage2_metadata, stage2_mapping = stage2_archive_metadata(stage2_archive)
        if args.stage2_csv and Path(args.stage2_csv).read_bytes() != stage2_metadata:
            raise ValueError("--stage2-csv differs from the supplied train archive")
        stage2_csv = out / "train/train.csv"
        stage2_csv.parent.mkdir(parents=True, exist_ok=True)
        stage2_csv.write_bytes(stage2_metadata)
    else:
        stage2_csv = args.stage2_csv or hf_hub_download(args.stage2_repo, "train/train.csv", repo_type="dataset",
                                                       revision=args.stage2_revision)
    tables["stage2"] = pd.read_csv(stage2_csv, dtype=str).fillna("")
    for table in tables.values():
        missing = {"orgl_img_path", "chng_img_path", "gt_path"} - set(table.columns)
        if missing:
            raise ValueError(f"missing train metadata columns: {missing}")
        for column in ("orgl_img_path", "chng_img_path", "gt_path"):
            table[column] = [safe_relative(p) if p else "" for p in table[column]]
    # A local server archive permits cheap complete mask statistics without downloading RGB files.
    areas: dict[str, float] = {}
    if args.download and not isinstance(archive_file, HTTPRangeFile):
        cached_stats = out / "stage1_all_mask_stats.csv"
        if cached_stats.exists():
            areas.update(pd.read_csv(cached_stats).set_index("mask_path")["area_frac"].to_dict())
        else:
            stats = []
            for i, path in enumerate(tables["stage1"]["gt_path"].unique()):
                member = path if path in names else "stage1/" + path
                info = mask_info(archive.read(member), count_values=False)
                areas[path] = info["area_frac"]
                stats.append({"mask_path": path, **info})
                if i % 5000 == 0:
                    print(f"stage1 mask stats {i}/{tables['stage1']['gt_path'].nunique()}", flush=True)
            pd.DataFrame(stats).to_csv(cached_stats, index=False)
    full = grouped_table(tables, args.seed, args.val_ratio)
    split_hash = hashlib.sha256(full[["stage", "chng_img_path", "group", "split"]].to_csv(index=False).encode()).hexdigest()
    previous = out / "manifest.json"
    if previous.exists() and json.loads(previous.read_text())["split_sha256"] != split_hash:
        raise ValueError("existing manifest split differs; use a new --out rather than changing experiment folds")
    full.to_csv(out / "all_rows.csv", index=False)
    selected = full if args.limit_per_stage is None else full.groupby(["stage", "split"], group_keys=False).head(args.limit_per_stage)
    if args.limit_per_stage is None and (args.stage1_train_limit is not None or args.stage1_val_limit is not None):
        parts = [full[full["stage"].eq("stage2")]]
        for split, limit in (("train", args.stage1_train_limit), ("val", args.stage1_val_limit)):
            part = full[full["stage"].eq("stage1") & full["split"].eq(split)]
            if split == "val" and limit is not None and areas:
                negative = part[part["gt_path"].map(areas).eq(0)]
                positive = part[part["gt_path"].map(areas).gt(0)]
                parts.extend([positive.sample(min(limit, len(positive)), random_state=args.seed),
                              negative.sample(min(args.stage1_val_neg_limit, len(negative)), random_state=args.seed)])
                continue
            parts.append(part if limit is None else part.sample(min(limit, len(part)), random_state=args.seed))
        selected = pd.concat(parts).sort_index()
    selected.to_csv(out / "selected_rows.csv", index=False)
    bad_originals: set[str] = set()
    if args.download:
        paths = {p: stage for row in selected.itertuples(index=False)
                 for p, stage in ((row.orgl_img_path, row.stage), (row.chng_img_path, row.stage), (row.gt_path, row.stage)) if p}
        stage1_paths = [p for p, stage in paths.items() if stage == "stage1"]
        # ZIP reader seeks between members and must stay serial.
        for i, path in enumerate(stage1_paths):
            destination = out / path
            if not destination.exists():
                member = path if path in names else "stage1/" + path
                if member not in names:
                    raise FileNotFoundError(path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + ".part")
                temporary.write_bytes(archive.read(member))
                temporary.replace(destination)
            if i % 100 == 0:
                print(f"stage1 files {i}/{len(stage1_paths)}", flush=True)
        stage2_paths = [p for p, stage in paths.items() if stage == "stage2"]
        if stage2_archive:
            extract_stage2_files(stage2_archive, stage2_mapping, stage2_paths, out)
        else:
            def fetch_stage2(path):
                hf_hub_download(args.stage2_repo, path, repo_type="dataset",
                                revision=args.stage2_revision, local_dir=out)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(fetch_stage2, stage2_paths))
        stats = []
        for path in selected["gt_path"].unique():
            info = mask_info((out / path).read_bytes(), count_values=args.limit_per_stage is not None)
            areas[path] = info["area_frac"]
            stats.append({"mask_path": path, **info})
        pd.DataFrame(stats).to_csv(out / "mask_stats.csv", index=False)
        for path in selected.loc[selected["split"].eq("val"), "chng_img_path"].drop_duplicates():
            try:
                with Image.open(out / path) as image:
                    image.convert("RGB").load()
            except OSError as exc:
                raise ValueError(f"Unreadable validation edit: {path}") from exc
        duplicate_originals = audit_original_duplicates(selected, out, bad_originals)
        if bad_originals:
            print(f"Excluded unreadable clean originals: {sorted(bad_originals)}", flush=True)
    manifest = make_manifest(selected, areas, bad_originals)
    manifest.to_csv(out / "index.csv", index=False)
    summary = {"split_sha256": split_hash, "seed": args.seed, "val_ratio": args.val_ratio,
               "stage2_revision": args.stage2_revision,
               "stage2_archive": args.stage2_archive,
               "metadata_sha256": {"stage1": hashlib.sha256(stage1_metadata).hexdigest(),
                                   "stage2": hashlib.sha256(Path(stage2_csv).read_bytes()).hexdigest()},
               "metadata_rows": full["stage"].value_counts().to_dict(),
               "selected_rows": {stage: part["split"].value_counts().to_dict() for stage, part in selected.groupby("stage")},
               "manifest_rows": len(manifest), "downloaded": args.download,
               "mask_threshold": ">128", "range_bytes": getattr(archive_file, "downloaded", 0),
               "duplicate_originals": duplicate_originals if args.download else None,
               "excluded_originals": sorted(bad_originals),
               "limitation": "Canonical source IDs link both stages; exact RGB hash audit covers downloaded originals only."
                              " Differently resized or re-encoded scenes rely on source IDs."}
    (out / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
