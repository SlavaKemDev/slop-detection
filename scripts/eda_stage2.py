"""Bounded stage2 train EDA: full CSV, at most 1,024 masks and 42 RGB files.

No test files or complete archives are read. Uses only NumPy and Pillow.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from PIL import Image, ImageDraw


REPO = "SlavaKemDev/slop-detection"


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if request and urlsplit(newurl).hostname != "huggingface.co":
            request.remove_header("Authorization")
        return request


def family(path):
    if "flux1filldev" in path:
        return "flux1filldev"
    if "flux1dev" in path:
        return "flux1dev"
    if re.search(r"_ps_[0-2]\.jpg$", path):
        return "ps"
    raise ValueError(f"Unknown train generator: {path}")


def scene_id(path):
    match = re.fullmatch(r"[a-f0-9]{12}_(\d+)_orig_1024\.jpg", Path(path).name)
    if not match:
        raise ValueError(f"Unknown original scene identifier: {path}")
    return match.group(1)


def summary(values):
    values = np.asarray(values)
    return {str(q): float(np.quantile(values, q)) for q in (0, .05, .25, .5, .75, .95, 1)}


def dice(a, b):
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/eda_stage2_cache"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--masks", type=int, default=512)
    args = parser.parse_args()
    if not 2 <= args.masks <= 1024:
        raise ValueError("Use 2..1024 sampled masks; this is a bounded EDA, not a dataset downloader")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    token_path = Path.home() / ".cache/huggingface/token"
    token = token_path.read_text().strip() if token_path.exists() else None

    def request(url, limit):
        with build_opener(SafeRedirect()).open(
            Request(url, headers={"Authorization": "Bearer " + token} if token else {}), timeout=60
        ) as response:
            data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("EDA download exceeds bounded per-file limit")
        return data

    revision_file = args.cache / "revision.txt"
    if not revision_file.exists():
        info = json.loads(request(f"https://huggingface.co/api/datasets/{REPO}", 8 * 1024**2))
        revision_file.write_text(info["sha"])
    revision = revision_file.read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Invalid pinned dataset revision")

    def download(path):
        if not path.startswith("train/") or ".." in Path(path).parts:
            raise ValueError("Only stage2 train paths are permitted")
        target = args.cache / path
        if not target.exists():
            data = request(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{path}", 8 * 1024**2)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return target

    table = download("train/train.csv")
    with table.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["chng_img_path"] for r in rows}) == len(rows)
    assert all(r["orgl_img_path"] for r in rows)
    original_rows = defaultdict(list)
    mask_rows = defaultdict(list)
    family_groups = defaultdict(set)
    family_scenes = defaultdict(set)
    scene_originals = defaultdict(set)
    scene_rows = defaultdict(list)
    for row in rows:
        original_rows[row["orgl_img_path"]].append(row)
        mask_rows[row["gt_path"]].append(row)
        family_groups[family(row["chng_img_path"])].add(row["orgl_img_path"])
        source = scene_id(row["orgl_img_path"])
        family_scenes[family(row["chng_img_path"])].add(source)
        scene_originals[source].add(row["orgl_img_path"])
        scene_rows[source].append(row)
    assert all(len({r["gt_path"] for r in group}) == 1 for group in original_rows.values())
    assert all(len({r["orgl_img_path"] for r in group}) == 1 for group in mask_rows.values())
    pools = {"ps": [], "flux": []}
    for mask, group in mask_rows.items():
        pools["ps" if family(group[0]["chng_img_path"]) == "ps" else "flux"].append(mask)
    rng = np.random.default_rng(42)
    sampled = []
    for pool in pools.values():
        sampled.extend(rng.choice(sorted(pool), min(len(pool), args.masks // 2), replace=False).tolist())
    with ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(download, sampled))
    print(f"Downloaded {len(sampled)} unique train masks", flush=True)

    mask_stats = []
    resized = {str(size): [] for size in (256, 384, 512, 768)}
    by_family_areas = defaultdict(list)
    weighted_areas = []
    for path in sampled:
        with Image.open(args.cache / path) as image:
            mode, size = image.mode, image.size
            array = np.array(image.convert("L"))
        binary = array > 127
        area = float(binary.mean())
        bbox = Image.fromarray(binary.astype("uint8") * 255).getbbox()
        stats = {"mask_path": path, "mode": mode, "width": size[0], "height": size[1],
                 "area_frac": area, "unique_values": np.unique(array).tolist(), "bbox": bbox,
                 "rows": len(mask_rows[path]), "pool": "ps" if path in pools["ps"] else "flux",
                 "scene_id": scene_id(mask_rows[path][0]["orgl_img_path"]),
                 "file_sha256": hashlib.sha256((args.cache / path).read_bytes()).hexdigest()}
        mask_stats.append(stats)
        weighted_areas.extend([area] * len(mask_rows[path]))
        for generator in {family(r["chng_img_path"]) for r in mask_rows[path]}:
            by_family_areas[generator].append(area)
        for target_size in resized:
            small = Image.fromarray(binary.astype("uint8") * 255).resize(
                (int(target_size), int(target_size)), Image.Resampling.NEAREST
            )
            back = np.array(small.resize(size, Image.Resampling.BILINEAR)) > 127
            resized[target_size].append(dice(binary, back))

    # Three area strata per pool illustrate a small, typical and large edit.
    selected = []
    for pool_name in pools:
        ordered = sorted((m for m in mask_stats if m["pool"] == pool_name), key=lambda m: m["area_frac"])
        selected.extend([ordered[int((len(ordered) - 1) * q)] for q in (.1, .5, .9)])
    image_paths = set()
    for stats in selected:
        group = mask_rows[stats["mask_path"]]
        image_paths.add(group[0]["orgl_img_path"])
        image_paths.update(r["chng_img_path"] for r in group)
    assert len(image_paths) <= 42
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(download, sorted(image_paths)))
    rgb_stats, comparisons = [], []
    for path in sorted(image_paths):
        with Image.open(args.cache / path) as image:
            tables = getattr(image, "quantization", None)
            rgb_stats.append({"path": path, "width": image.width, "height": image.height,
                              "mode": image.mode, "role": "original" if "/originals/" in path else family(path),
                              "jpeg_quantization_sha256": hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest(),
                              "jpeg_luma_dc": tables[0][0] if tables and 0 in tables else None})
    tile = 220
    sheet = Image.new("RGB", (tile * 7, (tile + 48) * len(selected)), "white")
    draw = ImageDraw.Draw(sheet)
    for group_number, stats in enumerate(selected):
        group = sorted(mask_rows[stats["mask_path"]], key=lambda r: r["chng_img_path"])
        with Image.open(args.cache / group[0]["orgl_img_path"]) as image:
            original_size = image.size
            original = np.array(image.convert("RGB").resize((stats["width"], stats["height"]), Image.Resampling.BICUBIC))
        with Image.open(args.cache / stats["mask_path"]) as image:
            binary = np.array(image.convert("L")) > 127
        for column, (path, label) in enumerate([(group[0]["orgl_img_path"], "original")] +
                                              [(r["chng_img_path"], family(r["chng_img_path"])) for r in group]):
            with Image.open(args.cache / path) as image:
                rgb = np.array(image.convert("RGB"))
            if column and binary.shape != rgb.shape[:2]:
                raise ValueError(f"Edited image and GT dimensions differ: {path}")
            if column and rgb.shape == original.shape and binary.shape == rgb.shape[:2]:
                difference = np.abs(rgb.astype(np.int16) - original.astype(np.int16)).mean(axis=2)
                comparisons.append({"path": path, "family": label,
                                    "original_size": original_size, "edited_size": (rgb.shape[1], rgb.shape[0]),
                                    "original_resized_for_alignment": original_size != (rgb.shape[1], rgb.shape[0]),
                                    "inside_mae": float(difference[binary].mean()) if binary.any() else 0,
                                    "outside_mae": float(difference[~binary].mean()),
                                    "outside_above16_frac": float((difference[~binary] > 16).mean())})
            overlay = rgb.copy()
            if binary.shape == rgb.shape[:2]:
                overlay[binary] = (.6 * overlay[binary] + .4 * np.array([255, 20, 60])).astype("uint8")
            preview = Image.fromarray(overlay)
            preview.thumbnail((tile, tile))
            x, y = column * tile, group_number * (tile + 48)
            sheet.paste(preview, (x, y))
            draw.text((x + 4, y + tile + 3), f"{label}; mask {100 * stats['area_frac']:.2f}%", fill="black")
            draw.text((x + 4, y + tile + 20), Path(path).name.split("_", 2)[1], fill="black")
    sheet.save(args.output / "stage2_samples.jpg", quality=90)

    values = np.array([m["area_frac"] for m in mask_stats])
    results = {
        "source": {"repo": REPO, "revision": revision, "train_csv_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
                   "seed": 42, "unique_masks_sampled": len(sampled), "rgb_files_sampled": len(image_paths),
                   "cache_bytes": sum(p.stat().st_size for p in args.cache.rglob("*") if p.is_file()),
                   "test_accessed": False},
        "metadata": {"rows": len(rows), "unique_originals": len(original_rows), "unique_masks": len(mask_rows),
                     "empty_original_paths": sum(not r["orgl_img_path"] for r in rows),
                     "generator_rows": dict(Counter(family(r["chng_img_path"]) for r in rows)),
                     "generator_original_groups": {k: len(v) for k, v in family_groups.items()},
                     "physical_original_size_counts": dict(Counter(len(group) for group in original_rows.values())),
                     "generator_physical_original_overlaps": {f"{a}/{b}": len(family_groups[a] & family_groups[b])
                                                              for a in family_groups for b in family_groups if a < b},
                     "canonical_scene_count": len(scene_originals),
                     "physical_originals_per_scene": dict(Counter(len(v) for v in scene_originals.values())),
                     "rows_per_scene": dict(Counter(len(v) for v in scene_rows.values())),
                     "generator_scene_groups": {k: len(v) for k, v in family_scenes.items()},
                     "generator_scene_overlaps": {f"{a}/{b}": len(family_scenes[a] & family_scenes[b])
                                                  for a in family_scenes for b in family_scenes if a < b}},
        "mask_sample": {"area_quantiles_by_original": summary(values), "area_quantiles_by_row_weight": summary(weighted_areas),
                        "unique_scenes": len({m["scene_id"] for m in mask_stats}),
                        "unique_file_hashes": len({m["file_sha256"] for m in mask_stats}),
                        "area_quantiles_by_generator": {k: summary(v) for k, v in by_family_areas.items()},
                        "area_below": {str(t): int((values < t).sum()) for t in (.001, .005, .01, .02, .05, .1)},
                        "empty_masks": int((values == 0).sum()),
                        "non_binary_masks": sum(not set(m["unique_values"]).issubset({0, 255}) for m in mask_stats),
                        "mode_counts": dict(Counter(m["mode"] for m in mask_stats)),
                        "resolution_counts": dict(Counter(f"{m['width']}x{m['height']}" for m in mask_stats)),
                        "ideal_resize_roundtrip_dice": {k: {"mean": float(np.mean(v)), "quantiles": summary(v)} for k, v in resized.items()}},
        "masks": mask_stats, "rgb_sample": rgb_stats, "paired_rgb_comparisons": comparisons,
    }
    (args.output / "stage2_eda.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: results[k] for k in ("source", "metadata", "mask_sample")}, indent=2), flush=True)


if __name__ == "__main__":
    assert family("train/images/00/abcdef123456_123_mask_segm.png_ps_0.jpg") == "ps"
    assert family("train/images/00/abcdef123456_123_flux1dev_0.jpg") == "flux1dev"
    assert family("train/images/00/abcdef123456_123_flux1filldev_0.jpg") == "flux1filldev"
    assert scene_id("train/originals/abcdef123456_123_orig_1024.jpg") == "123"
    assert scene_id("train/originals/abcdef123456_123_orig_1024.jpg") == scene_id("train/originals/123456abcdef_123_orig_1024.jpg")
    assert dice(np.zeros((2, 2), dtype=bool), np.zeros((2, 2), dtype=bool)) == 1
    assert dice(np.eye(2, dtype=bool), np.eye(2, dtype=bool)) == 1
    main()
