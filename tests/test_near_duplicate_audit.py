import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from scripts.audit_train_near_duplicates import audit, dhash, nearest, select_originals, sha256


class NearDuplicateAuditTests(unittest.TestCase):
    def fixture(self, root):
        y, x = np.mgrid[:96, :128]
        pixels = np.clip(128 + 80 * np.sin(x / 12) + 30 * np.cos(y / 18), 0, 255).astype(np.uint8)
        photo = Image.fromarray(pixels).convert("RGB")
        photo.save(root / "train.png")
        photo.save(root / "train-copy.png")
        photo.resize((187, 149), Image.Resampling.LANCZOS).save(root / "near-val.png")
        ImageOps.mirror(photo).save(root / "other-train.png")
        rows = [dict(img_path=path, group=group, split=fold, stage=stage, kind="src_neg", label=0)
                for path, group, fold, stage in [
                    ("train.png", "scene-a", "train", "stage1"),
                    ("train-copy.png", "scene-a", "train", "stage1"),
                    ("other-train.png", "scene-b", "train", "stage2"),
                    ("near-val.png", "scene-c", "val", "stage2")]]
        index = root / "index.csv"
        pd.DataFrame(rows).to_csv(index, index=False)
        hashes = []
        for row in rows:
            with Image.open(root / row["img_path"]) as image:
                rgb = np.asarray(image.convert("RGB"))
            hashes.append({**row, "pixel_sha256": hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()})
        pd.DataFrame(hashes).to_csv(root / "original_hashes.csv", index=False)
        return index

    def test_resized_photo_is_nearer_than_unrelated_and_audit_outputs_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = self.fixture(root)
            original, resized, unrelated = [dhash(root / path) for path in ("train.png", "near-val.png", "other-train.png")]
            self.assertEqual(original.shape, (128,))
            choice, distance = nearest(resized, np.stack([unrelated, original]))
            self.assertEqual(choice, 1)
            self.assertLess(distance, int(np.unpackbits(resized ^ unrelated).sum()))
            train, val, eligible, _ = select_originals(index, sha256(index))
            self.assertEqual(len(train), 2)  # Exact RGB copies are counted once.
            self.assertEqual(len(val), 1)
            self.assertEqual(eligible, 1)
            out = root / "audit"
            summary = audit(root, index, sha256(index), out)
            pairs = pd.read_csv(out / "nearest_pairs.csv")
            self.assertEqual(pairs.train_path.tolist(), ["train-copy.png"])
            self.assertEqual(pairs.val_path.tolist(), ["near-val.png"])
            self.assertEqual(pairs.val_split.tolist(), ["val"])
            self.assertEqual(pairs.train_split.tolist(), ["train"])
            self.assertEqual(summary["dhash_bits"], 1024)
            self.assertEqual(summary["nearest_pairs_sha256"], sha256(out / "nearest_pairs.csv"))
            self.assertEqual(summary["contact_sheet_sha256"], sha256(out / "closest_pairs.jpg"))
            self.assertLessEqual((out / "closest_pairs.jpg").stat().st_size, 500_000)
            self.assertEqual(json.loads((out / "audit.json").read_text()), summary)
            with self.assertRaises(FileExistsError):
                audit(root, index, sha256(index), out)

    def test_manifest_mismatch_and_crossfold_original_hashes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "Manifest SHA256"):
                select_originals(index, "wrong")
            path = root / "original_hashes.csv"
            hashes = pd.read_csv(path)
            hashes.loc[hashes.img_path.eq("near-val.png"), "pixel_sha256"] = hashes.loc[0, "pixel_sha256"]
            hashes.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "hashes cross folds"):
                select_originals(index, sha256(index))

    def test_sampling_uses_64_distinct_val_scenes_and_is_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = self.fixture(root)
            rows = pd.read_csv(index)
            hashes = pd.read_csv(root / "original_hashes.csv")
            added = pd.DataFrame([dict(img_path=f"val{i}.png", group=f"val-scene-{i}", split="val", stage="stage2",
                                      kind="src_neg", label=0, pixel_sha256=f"{i:064x}") for i in range(70)])
            pd.concat([rows, added.drop(columns="pixel_sha256")]).to_csv(index, index=False)
            pd.concat([hashes, added]).to_csv(root / "original_hashes.csv", index=False)
            _, first, eligible, _ = select_originals(index, sha256(index))
            np.random.random(30)
            _, second, _, _ = select_originals(index, sha256(index))
            self.assertEqual(eligible, 71)
            self.assertEqual(len(first), 64)
            self.assertEqual(first.group.nunique(), 64)
            self.assertEqual(first.img_path.tolist(), second.img_path.tolist())


if __name__ == "__main__":
    unittest.main()
