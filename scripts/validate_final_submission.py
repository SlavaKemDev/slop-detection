"""Validate a submission ZIP against exact test.csv metadata without GT.

Native sizes are checked only when --data is explicitly supplied for final
inference. For the original stage2 ZIP, use --path-prefix test_stage2/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic.sources import make_source


def safe_relative(name, directory=False):
    if not isinstance(name, str) or not name:
        raise ValueError("empty or invalid path")
    plain = name[:-1] if directory and name.endswith("/") else name
    path = PurePosixPath(plain)
    if (not plain or not path.parts or path.is_absolute() or ".." in path.parts or "\\" in plain
            or ":" in plain or "\0" in plain or str(path) != plain):
        raise ValueError(f"unsafe relative path: {name}")
    return path


def csv_rows(contents, columns):
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != columns:
        raise ValueError(f"CSV columns must be {columns}")
    rows = list(reader)
    if any(set(row) != set(columns) or any(value is None for value in row.values()) for row in rows):
        raise ValueError("malformed CSV row")
    return rows


def validate(submission, test_csv, data=None, path_prefix=""):
    metadata = Path(test_csv).read_bytes()
    expected = [row["img_path"] for row in csv_rows(metadata, ["img_path"])]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("test.csv must contain nonempty unique img_path rows")
    for path in expected:
        safe_relative(path)
    if path_prefix:
        if not path_prefix.endswith("/"):
            raise ValueError("path-prefix must be a relative directory ending in /")
        safe_relative(path_prefix, directory=True)
    source = make_source(str(data)) if data is not None else None
    with zipfile.ZipFile(submission) as archive:
        entries = archive.infolist()
        if len({item.filename for item in entries}) != len(entries):
            raise ValueError("duplicate ZIP member names")
        for item in entries:
            safe_relative(item.filename, directory=item.is_dir())
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"ZIP symlink is not allowed: {item.filename}")
        files = {item.filename for item in entries if not item.is_dir()}
        if "submission.csv" not in files:
            raise ValueError("submission.csv must be at ZIP root")
        rows = csv_rows(archive.read("submission.csv"), ["img_path", "prediction_path"])
        if [row["img_path"] for row in rows] != expected:
            raise ValueError("submission img_path rows must exactly match test.csv coverage and order")
        predictions = [row["prediction_path"] for row in rows]
        if len(set(predictions)) != len(predictions):
            raise ValueError("each row requires a distinct prediction_path")
        directories = set()
        for name in predictions:
            path = safe_relative(name)
            if path.parts[0] != "predictions" or len(path.parts) < 2 or path.suffix.lower() != ".png":
                raise ValueError(f"prediction must be a PNG inside predictions/: {name}")
            directories.update(str(parent) for parent in path.parents if str(parent) != ".")
        required_files = {"submission.csv", *predictions}
        if files != required_files:
            raise ValueError(f"ZIP file coverage differs: missing={len(required_files - files)}, extra={len(files - required_files)}")
        if any(item.filename[:-1] not in directories for item in entries if item.is_dir()):
            raise ValueError("ZIP contains extra directories")
        for row in rows:
            with Image.open(io.BytesIO(archive.read(row["prediction_path"]))) as mask:
                if mask.format != "PNG" or mask.mode != "L":
                    raise ValueError(f"mask must be PNG mode L: {row['prediction_path']}")
                if not set(np.unique(np.asarray(mask))).issubset({0, 255}):
                    raise ValueError(f"mask must contain only 0/255: {row['prediction_path']}")
                if source is not None:
                    with Image.open(io.BytesIO(source.read(path_prefix + row["img_path"]))) as image:
                        if mask.size != image.size:
                            raise ValueError(f"native mask size mismatch: {row['prediction_path']}: {mask.size} != {image.size}")
    digest = hashlib.sha256()
    with Path(submission).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"submission": str(Path(submission).resolve()), "submission_sha256": digest.hexdigest(),
            "test_csv_sha256": hashlib.sha256(metadata).hexdigest(),
            "rows": len(expected), "png_masks": len(predictions), "coverage_and_order_verified": True,
            "png_mode_and_binary_verified": True, "native_sizes_verified": source is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--data", default=None, help="explicit final-inference RGB directory or original test ZIP")
    parser.add_argument("--path-prefix", default="")
    args = parser.parse_args()
    print(json.dumps(validate(args.submission, args.test_csv, args.data, args.path_prefix), indent=2))


if __name__ == "__main__":
    main()
