import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from aic.roi import ROI_POLICY
from scripts.log_final_submission import log_submission


class SubmissionLoggingTest(unittest.TestCase):
    def test_offline_existing_run_hashes_and_pre_network_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "comet.json").write_text(json.dumps(dict(key="existing-training-key")))
            torch.save(dict(epoch=8, model=dict(weight=torch.zeros(1)), ema=dict(weight=torch.ones(1)),
                            args=dict(encoder="resnet18", decoder="unet", size=64, channels_last=True,
                                      encoder_normalization=True, forensic_fusion=True,
                                      decoder_channels=[64, 32, 16, 8, 8]),
                            best=dict(aic=.713, threshold=.7, cls_threshold=.2, min_area=.0001),
                            amp_dtype="bfloat16"), root / "best.pth")
            submission, validation = root / "submission.zip", root / "validation.json"
            submission.write_bytes(b"offline ZIP fixture, already checked by the validator")
            verified = dict(submission=str(submission), rows=2, png_masks=2, coverage_and_order_verified=True,
                            png_mode_and_binary_verified=True, native_sizes_verified=True,
                            submission_sha256=hashlib.sha256(submission.read_bytes()).hexdigest())
            validation.write_text(json.dumps(verified))
            experiment = mock.Mock(url="https://www.comet.com/workspace/project/existing-training-key")
            constructor = mock.Mock(return_value=experiment)
            with mock.patch.dict(sys.modules, {"comet_ml": types.SimpleNamespace(ExistingExperiment=constructor)}):
                result = log_submission(root, submission, validation)
                self.assertEqual(constructor.call_args.kwargs["previous_experiment"], "existing-training-key")
                self.assertEqual(result["checkpoint_sha256"], hashlib.sha256((root / "best.pth").read_bytes()).hexdigest())
                self.assertEqual(result["submission_sha256"], hashlib.sha256(submission.read_bytes()).hexdigest())
                self.assertEqual(result["weight_source"], "ema")
                self.assertTrue(result["encoder_normalization"])
                self.assertTrue(result["forensic_fusion"])
                self.assertEqual(result["decoder_channels"], [64, 32, 16, 8, 8])
                self.assertEqual(result["batch_size"], 1)
                self.assertNotIn("keep_small_masks", result)
                self.assertTrue(all(name.startswith("submission/submission/") for name in experiment.log_parameters.call_args.args[0]))
                experiment.log_metrics.assert_not_called()
                experiment.set_name.assert_not_called()
                self.assertEqual(experiment.log_asset.call_count, 2)
                self.assertEqual(json.loads(Path(str(submission) + ".comet.json").read_text()), result)
                calibrated = torch.load(root / "best.pth", map_location="cpu", weights_only=False)
                calibrated["args"]["keep_small_masks"] = True
                torch.save(calibrated, root / "best.pth")
                metadata = log_submission(root, submission, validation)
                self.assertIs(metadata["keep_small_masks"], True)
                for flag in (None, 0, 1, "True"):
                    calibrated["args"]["keep_small_masks"] = flag
                    torch.save(calibrated, root / "best.pth"); constructor.reset_mock()
                    with self.assertRaisesRegex(ValueError, "bool"):
                        log_submission(root, submission, validation)
                    constructor.assert_not_called()
                calibrated["args"].pop("keep_small_masks")
                calibrated["args"]["num_experts"] = 2
                calibrated["args"]["forensic_fusion"] = False
                calibrated["best"].update(threshold_expert0=.7, threshold_expert1=.9)
                torch.save(calibrated, root / "best.pth")
                metadata = log_submission(root, submission, validation)
                self.assertEqual((metadata["threshold_expert0"], metadata["threshold_expert1"]), (.7, .9))
                self.assertTrue(all(type(metadata[key]) is float for key in ("threshold_expert0", "threshold_expert1")))
                calibrated["args"].update(encoder="timm-efficientnet-b4", size=768, no_forensic_stem=False,
                    num_experts=1, encoder_normalization=False, forensic_fusion=False,
                    decoder_channels=[256, 128, 64, 32, 16], roi_policy=dict(ROI_POLICY))
                for key in ("threshold_expert0", "threshold_expert1"):
                    calibrated["best"].pop(key)
                torch.save(calibrated, root / "best.pth")
                metadata = log_submission(root, submission, validation)
                self.assertEqual(metadata["roi_policy"], ROI_POLICY)
                self.assertEqual(json.loads(Path(str(submission) + ".comet.json").read_text())["roi_policy"], ROI_POLICY)
                calibrated["args"]["roi_policy"]["version"] = 2
                torch.save(calibrated, root / "best.pth")
                constructor.reset_mock()
                with self.assertRaisesRegex(ValueError, "Unknown ROI"):
                    log_submission(root, submission, validation)
                constructor.assert_not_called()
                for flag in ("coverage_and_order_verified", "png_mode_and_binary_verified", "native_sizes_verified"):
                    with self.subTest(flag=flag):
                        constructor.reset_mock()
                        validation.write_text(json.dumps({**verified, flag: False}))
                        with self.assertRaises(ValueError):
                            log_submission(root, submission, validation)
                        constructor.assert_not_called()
                validation.write_text(json.dumps({**verified, "submission_sha256": "wrong"}))
                constructor.reset_mock()
                with self.assertRaisesRegex(ValueError, "changed"):
                    log_submission(root, submission, validation)
                constructor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
