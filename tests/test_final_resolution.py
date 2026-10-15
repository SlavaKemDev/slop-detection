import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from aic.engine import ValStats
from scripts.evaluate_final_resolution import (INFERENCE_SIZE, MASK_THRESHOLDS, PARENT_SHA256,
    export_checkpoint, main, resolution_parent)


class FinalResolutionTest(unittest.TestCase):
    def parent(self):
        parent = dict(args=dict(encoder="timm-efficientnet-b4", decoder="unet", size=768,
            no_forensic_stem=False, prepared_index=True, native_val=True, epochs=6,
            seed=42, channels_last=True), epoch=5,
            best=dict(aic=.7254, threshold=.95, cls_threshold=0., min_area=0.),
            manifest_sha256="fixed-manifest", amp_dtype="bfloat16",
            model={"weight": torch.tensor([1.])}, ema={"weight": torch.tensor([2.])},
            optimizer={"never": "export"})
        history = [dict(epoch=i, aic=.7254 if i == 5 else .6) for i in range(1, 7)]
        return parent, history

    def test_fixed_one_resolution_grid_and_export_preserve_frozen_ema_and_training_anchor(self):
        self.assertEqual(INFERENCE_SIZE, 832)
        np.testing.assert_array_equal(MASK_THRESHOLDS,
            np.unique(np.concatenate((np.round(np.arange(.05, .96, .05), 3), [.95, .975, .99, .995, .999]))))
        self.assertEqual(len(MASK_THRESHOLDS), 23)
        parent, history = self.parent()
        candidate = resolution_parent(parent, history, PARENT_SHA256)
        metadata = dict(recipe="single_resolution832", parent_training_size=768, inference_size=832,
                        epoch_semantics="parent_epoch5_anchor_only; no training epoch")
        exported = export_checkpoint(candidate, parent["ema"], parent["best"], metadata)
        self.assertIs(exported["model"], parent["ema"])
        self.assertIsNone(exported["ema"])
        self.assertEqual(exported["args"]["size"], 832)
        self.assertEqual(parent["args"]["size"], 768)
        self.assertEqual(exported["epoch"], 5)
        self.assertEqual(exported["manifest_sha256"], parent["manifest_sha256"])
        self.assertEqual(exported["posthoc"], metadata)
        self.assertFalse(set(exported) & {"optimizer", "scheduler", "scaler", "history"})
        self.assertIsNot(exported["args"], candidate["args"])
        self.assertNotIn("roi_policy", exported["args"])

    def test_parent_requires_exact_sha_completed_best_ema_and_legacy_architecture(self):
        parent, history = self.parent()
        for key, value in (("encoder", "tu-maxvit_tiny_tf_512.in1k"), ("decoder", "fpn"),
                           ("size", 832), ("no_forensic_stem", True), ("num_experts", 2),
                           ("encoder_normalization", True), ("forensic_fusion", True),
                           ("decoder_channels", [64, 32, 16, 8, 8]), ("roi_policy", {}),
                           ("prepared_index", False), ("native_val", False),
                           ("limit_train", 1), ("limit_val", 1)):
            bad = copy.deepcopy(parent)
            bad["args"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                resolution_parent(bad, history, PARENT_SHA256)
        for bad, records, digest in ((parent, history, "b" * 64), (parent, history[:5], PARENT_SHA256),
                ({**parent, "ema": None}, history, PARENT_SHA256),
                ({**parent, "posthoc": {"recipe": "unknown"}}, history, PARENT_SHA256),
                ({**parent, "epoch": 6}, history, PARENT_SHA256)):
            with self.subTest(parent=bad), self.assertRaises(ValueError):
                resolution_parent(bad, records, digest)

    def test_wrong_epoch_anchor_rejected_even_if_it_were_completed_best(self):
        parent, history = self.parent()
        parent["epoch"] = 4
        history[3]["aic"], history[4]["aic"] = .7254, .6
        with self.assertRaisesRegex(ValueError, "epoch5 anchor"):
            resolution_parent(parent, history, PARENT_SHA256)

    def test_mocked_run_uses_832_native_one_pass_exports_npz_and_logs_without_api(self):
        parent, history = self.parent()
        val = pd.DataFrame(dict(group=["scene-a", "scene-a"], img_path=["edited.jpg", "clean.jpg"],
            source=["ps", "source"], kind=["positive", "src_neg"], area_frac=[.02, 0.]))
        stats = ValStats(MASK_THRESHOLDS, np.tile([[.7], [0.]], (1, 23)),
            np.tile([[.1], [0.]], (1, 23)), np.array([1, 0]), np.ones(2))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "best.pth"
            path.write_bytes(b"synthetic header only; torch.load and SHA mocked")
            (root / "history.json").write_text(json.dumps(history))
            argv = ["evaluate_final_resolution", "--checkpoint", str(path), "--index", "unused",
                    "--data", "unused", "--out", str(root / "resolution")]
            sdk = mock.MagicMock()
            sdk.Experiment.return_value.url = "offline"
            sdk.Experiment.return_value.get_key.return_value = "offline-key"
            with mock.patch("sys.argv", argv), mock.patch.dict("sys.modules", comet_ml=sdk), \
                    mock.patch.dict("os.environ", COMET_API_KEY="synthetic", COMET_WORKSPACE="synthetic"), \
                    mock.patch("scripts.evaluate_final_resolution.torch.load", return_value=parent), \
                    mock.patch("scripts.evaluate_final_resolution.sha256", return_value=PARENT_SHA256), \
                    mock.patch("scripts.evaluate_final_resolution.final_validation", return_value=val) as validation, \
                    mock.patch("scripts.evaluate_final_resolution.make_source"), \
                    mock.patch("scripts.evaluate_final_resolution.ManipulationDataset") as dataset, \
                    mock.patch("scripts.evaluate_final_resolution.DataLoader") as loader, \
                    mock.patch("scripts.evaluate_final_resolution.frozen_model") as builder, \
                    mock.patch("scripts.evaluate_final_resolution.collect_val_stats", return_value=stats) as collect, \
                    mock.patch("builtins.print"):
                main()
            self.assertIs(validation.call_args.args[1], parent)
            self.assertEqual(dataset.call_args.args[3].size, 832)
            self.assertFalse(dataset.call_args.args[3].train)
            self.assertFalse(loader.call_args.kwargs["shuffle"])
            self.assertEqual(builder.call_args.args[0]["args"]["size"], 832)
            self.assertIs(builder.call_args.args[1], parent["ema"])
            collect.assert_called_once()
            self.assertTrue(collect.call_args.kwargs["native_masks"])
            self.assertNotIn("native_predict", collect.call_args.kwargs)
            sdk.Experiment.return_value.set_name.assert_called_once_with("b4-768-single-warm-resolution832")
            sdk.Experiment.return_value.end.assert_called_once()
            exported = torch.load(root / "resolution/best.pth", weights_only=False)
            self.assertEqual(exported["args"]["size"], 832)
            self.assertTrue(torch.equal(exported["model"]["weight"], parent["ema"]["weight"]))
            self.assertIsNone(exported["ema"])
            self.assertEqual(exported["posthoc"]["parent_training_size"], 768)
            self.assertEqual(exported["posthoc"]["strict_model_gflops"], 98.600911424)
            self.assertFalse(exported["posthoc"]["h100_latency_measured"])
            self.assertEqual(parent["args"]["size"], 768)
            with np.load(root / "resolution/validation_stats.npz", allow_pickle=False) as arrays:
                for key in ("thresholds", "dice", "area", "label", "cls_prob"):
                    np.testing.assert_array_equal(arrays[key], getattr(stats, key))
                for key in ("group", "img_path", "source", "kind"):
                    np.testing.assert_array_equal(arrays[key], val[key])
                np.testing.assert_array_equal(arrays["gt_area_frac"], val["area_frac"])
            summary = json.loads((root / "resolution/summary.json").read_text())
            self.assertIn("resolution832_at_parent_gates", summary)
            self.assertNotIn("reference_replay_delta_aic", summary)
            self.assertEqual(summary["parent_saved_best"], parent["best"])
            self.assertTrue(all((root / "resolution" / name).is_file() for name in
                                 ("best.json", "summary.json", "comet.json", "split.json")))

    def test_existing_out_rejected_before_loading_weights_or_auth(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ["evaluate_final_resolution", "--checkpoint", "unused", "--index", "unused",
                    "--data", "unused", "--out", directory]
            with mock.patch("sys.argv", argv), mock.patch("scripts.evaluate_final_resolution.torch.load") as load, \
                    self.assertRaisesRegex(FileExistsError, "fresh"):
                main()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
