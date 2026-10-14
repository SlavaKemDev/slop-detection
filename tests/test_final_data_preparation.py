import io
import csv
import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from PIL import Image

from scripts.prepare_final_data import HTTPRangeFile, audit_original_duplicates, canonical_id, extract_stage2_files, grouped_table, make_manifest, safe_relative, stage2_archive_metadata
from scripts.prepare_stage2_hf import prepare_archive, repository_path


class FinalPreparationTests(unittest.TestCase):
    def test_scene_variants_cross_stages_keep_one_fold(self):
        tables = {
            "stage1": pd.DataFrame([{"orgl_img_path": "stage1/src/abcdefgh1234_000000407614.jpg",
                                      "chng_img_path": "stage1/img/ab1234_coco_000000407614_brushnet.jpg",
                                      "gt_path": "stage1/mask/first.png"}]),
            "stage2": pd.DataFrame([{"orgl_img_path": f"train/originals/{prefix}_407614_orig_1024.jpg",
                                      "chng_img_path": f"train/images/{prefix}_407614_mask_segm.png_{family}_0.jpg",
                                      "gt_path": f"train/masks/{prefix}_407614_mask.png"}
                                     for prefix, family in (("0123456789ab", "ps"), ("abcdef012345", "flux1dev"))]),
        }
        # Original hashes are hex; use a valid prefix for the stage1 source too.
        tables["stage1"].loc[0, "orgl_img_path"] = "stage1/src/0123456789ab_000000407614.jpg"
        rows = grouped_table(tables)
        self.assertEqual(rows["group"].nunique(), 1)
        self.assertEqual(rows["split"].nunique(), 1)
        manifest = make_manifest(rows, dict.fromkeys(rows["gt_path"], 0.1))
        self.assertEqual(manifest[manifest["label"].eq(0)]["split"].nunique(), 1)
        self.assertEqual(manifest[manifest["stage"].eq("stage2")]["recompress"].max(), 0)

    def test_canonical_source_and_path_boundary(self):
        self.assertEqual(canonical_id("a0123456789b_coco_000000407614_inpaintanything.jpg"),
                         canonical_id("b0123456789a_407614_mask_segm.png_flux1dev.jpg"))
        self.assertEqual(canonical_id("a0123456789b_raise_rbda4cda5t_Q72_removeanything.jpg"),
                         canonical_id("b0123456789a_rbda4cda5t_Q95.jpg"))
        self.assertNotEqual(canonical_id("a0123456789b_D17_I_nat_0074_small_0.jpg"),
                            canonical_id("b0123456789a_D17_I_nat_0080_large_0.jpg"))
        for unsafe in ("../secret", "/etc/passwd", "train/../../secret"):
            with self.assertRaises(ValueError):
                safe_relative(unsafe)

    def test_zip_ranges_and_reject_non_range_server(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("stage1/train.csv", "x,y\n1,2\n")
        payload = data.getvalue()

        class Response:
            status_code = 206

            def __init__(self, start, end):
                self.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}
                self.raw = io.BytesIO(payload[start:end + 1])

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

        class Session:
            def get(self, url, headers, **_):
                start, end = map(int, headers["Range"].split("=")[1].split("-"))
                return Response(start, end)

        with patch("scripts.prepare_final_data.requests.Session", Session):
            remote = HTTPRangeFile("https://example.invalid/train_stage1.zip")
            with zipfile.ZipFile(remote) as archive:
                self.assertEqual(archive.read("stage1/train.csv"), b"x,y\n1,2\n")
        response = Response(0, 0)
        response.status_code = 200
        with self.assertRaises(RuntimeError):
            HTTPRangeFile._check(response)

    def test_pixel_duplicate_cross_fold_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (2, 2), "red").save(root / "a.png")
            Image.new("RGB", (2, 2), "red").save(root / "b.png")
            rows = pd.DataFrame({"orgl_img_path": ["a.png", "b.png"], "group": ["a", "b"],
                                 "split": ["train", "val"]})
            with self.assertRaisesRegex(ValueError, "crosses folds"):
                audit_original_duplicates(rows, root)

    def test_stage2_archive_matches_hf_paths_csv_and_fixed_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "stage2.zip"
            names = ["stage2/train/src/0123456789ab_407614_orig_1024.jpg",
                     "stage2/train/img/0123456789ab_407614_mask_segm.png_ps_0.jpg",
                     "stage2/train/mask/0123456789ab_407614_mask_segm_1024.png"]
            stream = io.StringIO(newline="")
            writer = csv.writer(stream)
            writer.writerow(["orgl_img_path", "chng_img_path", "gt_path"])
            writer.writerow(names)
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("stage2/train.csv", stream.getvalue())
                for name in names:
                    archive.writestr(name, b"unchanged pixels")
            expected = root / "hf"
            prepare_archive(path, expected)
            expected_metadata = (expected / "train/train.csv").read_bytes()
            with zipfile.ZipFile(path) as archive:
                with patch("scripts.prepare_final_data.STAGE2_CSV_SHA256", hashlib.sha256(expected_metadata).hexdigest()):
                    metadata, mapping = stage2_archive_metadata(archive)
                self.assertEqual(metadata, expected_metadata)
                out = root / "adapted"
                paths = [repository_path(name) for name in names]
                extract_stage2_files(archive, mapping, paths, out)
                for name in names:
                    self.assertEqual((out / repository_path(name)).read_bytes(), b"unchanged pixels")
                old = pd.read_csv(io.BytesIO(expected_metadata), dtype=str)
                adapted = pd.read_csv(io.BytesIO(metadata), dtype=str)
                pd.testing.assert_frame_equal(grouped_table({"stage2": old}), grouped_table({"stage2": adapted}))
                with self.assertRaisesRegex(ValueError, "pinned stage2"):
                    stage2_archive_metadata(archive)

    def test_stage2_archive_rejects_non_train_member(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("test_stage2/test.csv", "img_path\nunused.jpg\n")
        with zipfile.ZipFile(data) as archive:
            with self.assertRaisesRegex(ValueError, "Expected stage2 train"):
                stage2_archive_metadata(archive)

    def test_unreadable_original_exclusion_keeps_edit_and_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = "4f5e7c2a8bd2_000000178040.jpg"
            edit = "0123456789ab_coco_000000178040_inpaintanything.jpg"
            (root / original).write_bytes(b"invalid JPEG")
            Image.new("RGB", (2, 2), "red").save(root / edit)
            rows = grouped_table({"stage1": pd.DataFrame({"orgl_img_path": [original],
                                                         "chng_img_path": [edit], "gt_path": ["mask.png"]})})
            before = rows.copy(deep=True)
            excluded = set()
            self.assertEqual(audit_original_duplicates(rows, root, excluded), 0)
            self.assertEqual(excluded, {original})
            manifest = make_manifest(rows, {"mask.png": 0.25}, excluded)
            self.assertEqual(manifest["img_path"].tolist(), [edit])
            self.assertEqual(manifest["group"].tolist(), rows["group"].tolist())
            self.assertEqual(manifest["split"].tolist(), rows["split"].tolist())
            self.assertEqual(manifest["label"].tolist(), [1])
            pd.testing.assert_frame_equal(rows, before)
            logged = pd.read_csv(root / "unreadable_originals.csv")
            self.assertEqual(logged["img_path"].tolist(), [original])
            self.assertTrue(logged.loc[0, "error"])


if __name__ == "__main__":
    unittest.main()
