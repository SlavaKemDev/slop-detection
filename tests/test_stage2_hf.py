import csv
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile


spec = importlib.util.spec_from_file_location(
    "prepare_stage2_hf", Path(__file__).resolve().parents[1] / "scripts/prepare_stage2_hf.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Stage2PreparationTest(unittest.TestCase):
    def test_download_checks_sha256_before_accepting_archive(self):
        for content, valid in [(b"expected", True), (b"different", False)]:
            with self.subTest(valid=valid), tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "fixture.zip"
                response = io.BytesIO(json.dumps({"href": "https://example.test/fixture.zip"}).encode())
                def transfer(command, **kwargs):
                    Path(command[command.index("--output") + 1]).write_bytes(content)
                with mock.patch.object(module, "urlopen", return_value=response) as api, mock.patch.object(
                    module.subprocess, "run", side_effect=transfer
                ) as curl, mock.patch.dict(module.PUBLIC_LINKS, {"fixture.zip": "https://disk.360.yandex.ru/d/fixture"}), mock.patch.dict(
                    module.ARCHIVES, {"fixture.zip": hashlib.sha256(b"expected").hexdigest()}
                ):
                    if valid:
                        module.download("fixture.zip", target)
                        self.assertEqual(target.read_bytes(), content)
                    else:
                        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                            module.download("fixture.zip", target)
                        self.assertFalse(target.exists())
                api.assert_called_once()
                self.assertTrue(api.call_args.args[0].startswith(module.YANDEX_PUBLIC_DOWNLOAD + "?public_key="))
                self.assertIn("--continue-at", curl.call_args.args[0])
                self.assertEqual(curl.call_args.args[0][-1], "https://example.test/fixture.zip")

    def test_verified_existing_archive_is_reused_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "fixture.zip"
            target.write_bytes(b"expected")
            with mock.patch.object(module, "urlopen") as api, mock.patch.object(module.subprocess, "run") as curl, mock.patch.dict(
                module.ARCHIVES, {"fixture.zip": hashlib.sha256(b"expected").hexdigest()}
            ):
                module.download("fixture.zip", target)
            api.assert_not_called()
            curl.assert_not_called()

    def test_train_paths_resolve_and_binary_files_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "train.zip"
            paths = ["stage2/train/src/source.jpg", "stage2/train/img/edited.jpg", "stage2/train/mask/mask.png"]
            content = b"original bytes\x00\xff"
            with ZipFile(archive, "w") as zip_file:
                for path in paths:
                    zip_file.writestr(path, content)
                table = io.StringIO()
                writer = csv.writer(table)
                writer.writerow(["orgl_img_path", "chng_img_path", "gt_path"])
                writer.writerow(paths)
                zip_file.writestr("stage2/train.csv", table.getvalue())
            output = root / "out"
            module.prepare_archive(archive, output)
            with (output / "train/train.csv").open() as stream:
                row = next(csv.DictReader(stream))
            for path in row.values():
                self.assertEqual((output / path).read_bytes(), content)
            self.assertNotEqual(row["chng_img_path"], paths[1])
            self.assertEqual(row["orgl_img_path"], "train/originals/source.jpg")
            self.assertEqual(row["gt_path"], "train/masks/mask.png")

    def test_test_paths_order_and_original_tables_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "test.zip"
            table = b"img_path\ntest_stage2_img/b.jpg\ntest_stage2_img/a.jpg\n"
            template = b"img_path,prediction_path\ntest_stage2_img/b.jpg,predictions/b_pred.png\ntest_stage2_img/a.jpg,predictions/a_pred.png\n"
            with ZipFile(archive, "w") as zip_file:
                zip_file.writestr("test_stage2/test.csv", table)
                zip_file.writestr("test_stage2/submission.csv", template)
                zip_file.writestr("test_stage2/test_stage2_img/a.jpg", b"A")
                zip_file.writestr("test_stage2/test_stage2_img/b.jpg", b"B")
            output = root / "out"
            module.prepare_archive(archive, output)
            self.assertEqual((output / "test/test.csv").read_bytes(), table)
            self.assertEqual((output / "test/submission.csv").read_bytes(), template)
            with (output / "test/submission.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["img_path"] for row in rows], ["test_stage2_img/b.jpg", "test_stage2_img/a.jpg"])
            self.assertEqual(rows[0]["prediction_path"], "predictions/b_pred.png")
            self.assertEqual((output / "test/images/b.jpg").read_bytes(), b"B")

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "datasets is installed in the remote preparation environment")
    def test_split_metadata_has_image_features_and_unlabelled_test(self):
        from datasets import Image, load_dataset

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train").mkdir()
            (root / "test").mkdir()
            (root / "train/train.csv").write_text(
                "orgl_img_path,chng_img_path,gt_path\ntrain/originals/a.jpg,train/images/00/b.jpg,train/masks/a.png\n"
            )
            (root / "test/test.csv").write_text("img_path\ntest_stage2_img/c.jpg\n")
            module.write_split_metadata(root, "owner/dataset")
            dataset = load_dataset("parquet", data_files={
                split: str(root / split / "metadata.parquet") for split in ["train", "test"]
            }, streaming=True)
            self.assertEqual(set(dataset), {"train", "test"})
            for split in dataset:
                self.assertIsInstance(dataset[split].features["image"], Image)
                dataset[split] = dataset[split].cast_column("image", Image(decode=False))
                dataset[split] = dataset[split].cast_column("mask", Image(decode=False))
                dataset[split] = dataset[split].cast_column("original_image", Image(decode=False))
            train = next(iter(dataset["train"]))
            test = next(iter(dataset["test"]))
            self.assertEqual(train["image"], {"path": "hf://datasets/owner/dataset/train/images/00/b.jpg", "bytes": None})
            self.assertIsNone(test["mask"])
            self.assertIsNone(test["original_image"])
            self.assertEqual(test["img_path"], "test_stage2_img/c.jpg")

    def test_unsafe_zip_path_is_rejected_before_writing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "unsafe.zip"
            with ZipFile(archive, "w") as zip_file:
                zip_file.writestr("stage2/../../escape.txt", b"unsafe")
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP path"):
                module.prepare_archive(archive, root / "out")
            self.assertFalse((root / "escape.txt").exists())


if __name__ == "__main__":
    unittest.main()
