import argparse
import csv
import io
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from aic import predict
from scripts.validate_final_submission import validate


def table_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def image_bytes(array, format="PNG"):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format=format)
    return stream.getvalue()


def write_zip(path, entries):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Duplicate name:")
        with zipfile.ZipFile(path, "w") as archive:
            for name, contents in entries:
                archive.writestr(name, contents)


class FinalSubmissionTest(unittest.TestCase):
    def test_native_stage2_zip_contract_and_invalid_submissions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(img_path="test_stage2_img/a.jpg", prediction_path="predictions/a_pred.png"),
                    dict(img_path="test_stage2_img/b.jpg", prediction_path="predictions/b_pred.png")]
            test_csv = root / "test.csv"
            test_csv.write_bytes(table_bytes([dict(img_path=r["img_path"]) for r in rows], ["img_path"]))
            original = root / "test_stage2.zip"
            write_zip(original, [("test_stage2/" + row["img_path"], image_bytes(np.zeros((*shape, 3), np.uint8), "JPEG"))
                                 for row, shape in zip(rows, [(41, 53), (77, 62)])])
            entries = [("submission.csv", table_bytes(rows, ["img_path", "prediction_path"])),
                       (rows[0]["prediction_path"], image_bytes(np.zeros((41, 53), np.uint8))),
                       (rows[1]["prediction_path"], image_bytes(np.full((77, 62), 255, np.uint8)))]
            submission = root / "submission.zip"
            write_zip(submission, entries)
            report = validate(submission, test_csv, original, "test_stage2/")
            self.assertEqual(report["rows"], 2)
            self.assertEqual(report["png_masks"], 2)
            self.assertTrue(report["native_sizes_verified"])
            self.assertFalse(validate(submission, test_csv)["native_sizes_verified"])

            reused = [rows[0], {**rows[1], "prediction_path": rows[0]["prediction_path"]}]
            bad_cases = {
                "order": [("submission.csv", table_bytes(rows[::-1], ["img_path", "prediction_path"]))] + entries[1:],
                "missing row": [("submission.csv", table_bytes(rows[:1], ["img_path", "prediction_path"]))] + entries[1:],
                "reused mask": [("submission.csv", table_bytes(reused, ["img_path", "prediction_path"]))] + entries[1:],
                "missing PNG": entries[:-1],
                "extra file": entries + [("notes.txt", b"extra")],
                "duplicate member": entries + [entries[1]],
                "unsafe directory": entries + [("/predictions/", b"")],
                "traversal directory": entries + [("predictions/../../", b"")],
                "RGB mask": entries[:1] + [(entries[1][0], image_bytes(np.zeros((41, 53, 3), np.uint8)))] + entries[2:],
                "nonbinary mask": entries[:1] + [(entries[1][0], image_bytes(np.full((41, 53), 127, np.uint8)))] + entries[2:],
                "native size": entries[:1] + [(entries[1][0], image_bytes(np.zeros((42, 53), np.uint8)))] + entries[2:],
            }
            for name, malformed in bad_cases.items():
                with self.subTest(case=name):
                    write_zip(submission, malformed)
                    with self.assertRaises(ValueError):
                        validate(submission, test_csv, original, "test_stage2/")

    def test_predict_rejects_filename_collision_before_data_read_or_output_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test_csv = root / "test.csv"
            test_csv.write_bytes(table_bytes([dict(img_path="first/same.jpg"), dict(img_path="second/same.jpg")], ["img_path"]))
            args = argparse.Namespace(checkpoint="unused.pth", threshold=None, cls_threshold=None,
                                      min_area=None, use_ema=True, test_csv=test_csv, out=root / "output")
            checkpoint = dict(args=dict(encoder="resnet18", decoder="unet", no_forensic_stem=True), model={}, ema=None)
            with mock.patch.object(predict, "parse_args", return_value=args), \
                    mock.patch.object(predict.torch.cuda, "is_available", return_value=False), \
                    mock.patch.object(predict.torch, "load", return_value=checkpoint), \
                    mock.patch.object(predict, "build_model"), \
                    mock.patch.object(predict, "make_source") as source:
                with self.assertRaisesRegex(ValueError, "distinct filename stems"):
                    predict.main()
                source.assert_not_called()
            self.assertFalse(args.out.exists())


if __name__ == "__main__":
    unittest.main()
