import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from aic.engine import ValStats, tune_thresholds
from scripts.evaluate_single_soup import (MANIFEST_SHA256, MAXVIT_PARENT_SHA256, average_state,
    export_soup, frozen_model, main, validate_parents)


class SingleSoupTest(unittest.TestCase):
    def parents(self):
        a = dict(args=dict(encoder="timm-efficientnet-b4", decoder="unet", size=768,
                          no_forensic_stem=False, num_experts=1, prepared_index=True, native_val=True,
                          epochs=2, seed=42, channels_last=True),
                 epoch=2, best=dict(aic=.7), manifest_sha256="fixed-manifest", amp_dtype="bfloat16",
                 initialization=dict(parent_checkpoint_sha256="a" * 64, parent_epoch=8, source_state="ema"))
        history = [dict(epoch=1, aic=.6), dict(epoch=2, aic=.7)]
        return a, copy.deepcopy(a), history, copy.deepcopy(history)

    def maxvit_parents(self):
        a, b, _, _ = self.parents()
        for parent in (a, b):
            parent["args"].update(encoder="tu-maxvit_tiny_tf_512.in1k", size=576,
                encoder_normalization=True, forensic_fusion=True, decoder_channels=[64, 32, 16, 8, 8],
                epochs=6, epoch_samples=16000, batch_size=8, num_workers=6, positive_only_dice=True,
                lr=.00003, encoder_lr_scale=1., ema_decay=.99, stage2_fraction=.75, neg_fraction=.3,
                aug_preset="base", stage2_aug_preset="lightfreq", bce_weight=1., dice_weight=1., cls_weight=.5,
                focal=False, weight_decay=.01, warmup_ratio=.05)
            parent.update(manifest_sha256=MANIFEST_SHA256, model={"weight": torch.tensor([99.])},
                          ema={"weight": torch.tensor([2.])})
            parent["initialization"].update(parent_checkpoint_sha256=MAXVIT_PARENT_SHA256, parent_epoch=12)
        b["args"]["v5_core_loss"] = True
        b["ema"]["weight"] = torch.tensor([4.])
        history = [dict(epoch=i, aic=.7 if i == 2 else .6) for i in range(1, 7)]
        return a, b, history, copy.deepcopy(history)

    def test_half_average_includes_encoder_classifier_and_bn_and_preserves_a_counters(self):
        a = {"encoder.weight": torch.tensor([9., 11.], requires_grad=True),
             "classifier.weight": torch.tensor([7.]), "bn.running_mean": torch.tensor([2.]),
             "bn.running_var": torch.tensor([3.]), "bn.num_batches_tracked": torch.tensor(3),
             "enabled": torch.tensor(True)}
        b = {key: value.detach().clone() + 4 if value.dtype.is_floating_point else torch.zeros_like(value)
             for key, value in a.items()}
        b["bn.num_batches_tracked"] = torch.tensor(99)
        before = {key: value.detach().clone() for key, value in a.items()}
        result = average_state(a, b)
        for key in a:
            expected = before[key] + 2 if a[key].dtype.is_floating_point else before[key]
            self.assertTrue(torch.equal(result[key], expected), key)
            self.assertTrue(torch.equal(a[key], before[key]), key)
            self.assertFalse(result[key].requires_grad)
            self.assertNotEqual(result[key].data_ptr(), a[key].data_ptr())
        maximum = torch.tensor([torch.finfo(torch.float32).max])
        self.assertTrue(torch.equal(average_state({"x": maximum}, {"x": maximum})["x"], maximum))

    def test_bad_state_keys_shapes_dtypes_layouts_and_nonfinite_values_are_rejected(self):
        good = {"x": torch.tensor([1., 2.])}
        invalid = [{}, {"other": good["x"]}, {"x": torch.ones(1)}, {"x": torch.ones(2, dtype=torch.float64)},
                   {"x": "not a tensor"}, {"x": torch.empty(2, device="meta")},
                   {"x": torch.tensor([complex(1), 2j])},
                   {"x": torch.sparse_coo_tensor(torch.tensor([[0]]), torch.ones(1), (2,))}]
        for bad in invalid:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                average_state(good, bad)
        for invalid in (float("nan"), float("inf"), -float("inf")):
            bad = {"x": torch.tensor([1., invalid])}
            for left, right in ((good, bad), (bad, good)):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Non-finite parent"):
                    average_state(left, right)

    def test_completed_native_common_ema_lineage_and_legacy_architecture_defaults(self):
        a, b, history_a, history_b = self.parents()
        b["args"].update(decoder_channels=[256, 128, 64, 32, 16], encoder_normalization=False, forensic_fusion=False)
        validate_parents(a, b, history_a, history_b)
        for key, value in [("encoder", "resnet18"), ("decoder", "fpn"), ("size", 512),
                           ("no_forensic_stem", True), ("num_experts", 2), ("encoder_normalization", True),
                           ("forensic_fusion", True), ("decoder_channels", [64, 32, 16, 8, 8]),
                           ("prepared_index", False), ("native_val", False), ("limit_train", 1), ("limit_val", 1),
                           ("channels_last", False), ("seed", 7), ("preprocessed", True), ("epochs", True)]:
            bad = copy.deepcopy(b)
            bad["args"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_parents(a, bad, history_a, history_b)
        for key, value in [("manifest_sha256", "other"), ("amp_dtype", "float16"),
                           ("initialization", None), ("posthoc", {"recipe": "other"}),
                           ("best", {"aic": .7, "threshold_expert0": .5}), ("epoch", 1)]:
            bad = {**b, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_parents(a, bad, history_a, history_b)
        for key, value in [("parent_checkpoint_sha256", "b" * 64), ("parent_epoch", 7), ("source_state", "model")]:
            bad = {**b, "initialization": {**b["initialization"], key: value}}
            with self.subTest(lineage=key), self.assertRaisesRegex(ValueError, "baseline EMA"):
                validate_parents(a, bad, history_a, history_b)
        for changed in (history_b[:1], [dict(epoch=1, aic=.8), history_b[1]],
                        [history_b[0], dict(epoch=2, aic=float("nan"))]):
            with self.subTest(history=changed), self.assertRaises(ValueError):
                validate_parents(a, b, history_a, changed)

    def test_export_marks_epoch_as_parent_anchor_and_carries_only_frozen_inference_state(self):
        a, _, _, _ = self.parents()
        a.update(model={"x": torch.zeros(1)}, ema={"x": torch.ones(1)}, optimizer={"step": 9}, history=["trained"])
        state, best = {"x": torch.tensor([3.])}, dict(aic=.72, threshold=.95, cls_threshold=0., min_area=0.)
        metadata = dict(recipe="single_weight_soup05", alpha=.5, parent_a_sha256="a", parent_b_sha256="b",
                        epoch_semantics="parent_a_anchor_only; soup is posthoc and has no trained epoch")
        exported = export_soup(a, state, best, metadata)
        self.assertIs(exported["model"], state)
        self.assertIsNone(exported["ema"])
        self.assertEqual(exported["epoch"], a["epoch"])
        self.assertEqual(exported["posthoc"], metadata)
        self.assertEqual(exported["best"], best)
        self.assertEqual(exported["args"], a["args"])
        self.assertIsNot(exported["args"], a["args"])
        self.assertFalse(set(exported) & {"optimizer", "scheduler", "scaler", "history"})

    def test_existing_output_rejected_before_loading_weights_or_comet(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ["evaluate_single_soup", "--checkpoint-a", "unused-a", "--checkpoint-b", "unused-b",
                    "--index", "unused-index", "--data", "unused-data", "--out", str(Path(directory))]
            with mock.patch("sys.argv", args), mock.patch("scripts.evaluate_single_soup.torch.load") as load, \
                    self.assertRaisesRegex(FileExistsError, "fresh"):
                main()
            load.assert_not_called()

    def test_exact_maxvit_pair_requires_small_policy_common_base12_and_full_six_epochs(self):
        a, b, ha, hb = self.maxvit_parents()
        validate_parents(a, b, ha, hb, keep_small_masks=True)
        validate_parents(b, a, hb, ha, keep_small_masks=True)
        with self.assertRaisesRegex(ValueError, "keep-small"):
            validate_parents(a, b, ha, hb)
        for key, value in (("size", 544), ("num_experts", 2), ("encoder_normalization", False),
                           ("forensic_fusion", False), ("decoder_channels", [128, 64, 32, 16, 8]),
                           ("epochs", 5), ("epoch_samples", 15000), ("seed", 1), ("channels_last", False),
                           ("positive_only_dice", False), ("lr", .00002), ("encoder_lr_scale", .2),
                           ("ema_decay", .999), ("stage2_fraction", .5), ("neg_fraction", .5),
                           ("stage2_aug_preset", None), ("preprocessed", True), ("mask_data", "other"),
                           ("native_crop", True), ("roi_warm_start", True), ("roi_policy", {}),
                           ("keep_small_masks", True), ("keep_small_masks", 1), ("v5_core_loss", False),
                           ("v5_core_loss", 1), ("bce_weight", 2.), ("focal", True)):
            bad = copy.deepcopy(b)
            bad["args"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_parents(a, bad, ha, hb, True)
        for change in (dict(ema=None), dict(amp_dtype="float16"), dict(posthoc={"recipe": "other"}),
                       dict(roi_coarse={}), dict(manifest_sha256="other")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_parents(a, {**b, **change}, ha, hb, True)
        for key, value in (("parent_checkpoint_sha256", "a" * 64), ("parent_epoch", 13)):
            changed = copy.deepcopy((a, b))
            for parent in changed:
                parent["initialization"][key] = value
            with self.subTest(lineage=key), self.assertRaisesRegex(ValueError, "base EMA12"):
                validate_parents(*changed, ha, hb, True)
        for history in (hb[:-1], [{**row, "aic": .8} if row["epoch"] == 6 else row for row in hb]):
            with self.assertRaises(ValueError):
                validate_parents(a, b, ha, history, True)
        for flag in (1, "true", None, np.bool_(True)):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "bool"):
                validate_parents(a, b, ha, hb, flag)

    def test_frozen_builder_restores_normalization_fusion_geometry_and_slim_widths(self):
        a, _, _, _ = self.maxvit_parents()
        dummy = mock.MagicMock()
        dummy.to.return_value = dummy
        dummy.eval.return_value = dummy
        with mock.patch("scripts.evaluate_final_thresholds.build_model", return_value=dummy) as build:
            self.assertIs(frozen_model(a, a["ema"], "cpu"), dummy)
        build.assert_called_once_with(encoder="tu-maxvit_tiny_tf_512.in1k", decoder="unet", encoder_weights=None,
            use_forensic_stem=True, num_experts=1, encoder_normalization=True, forensic_fusion=True,
            decoder_channels=(64, 32, 16, 8, 8), img_size=576)
        dummy.load_state_dict.assert_called_once_with(a["ema"], strict=True)
        dummy.to.assert_any_call(memory_format=torch.channels_last)

    def test_b4_default_main_keeps_legacy_nineteen_thresholds_and_gates(self):
        a, b, ha, hb = self.parents()
        a.update(model={"weight": torch.tensor([99.])}, ema={"weight": torch.tensor([2.])})
        b.update(model={"weight": torch.tensor([4.])}, ema=None)  # Legacy model fallback remains valid.
        thresholds = np.round(np.arange(.05, .96, .05), 3)
        val = pd.DataFrame(dict(group=["g", "g"], img_path=["edited.jpg", "clean.jpg"],
            source=["ps", "ps"], kind=["stage2_pos", "src_neg"], area_frac=[.1, 0.], label=[1, 0]))
        stats = ValStats(thresholds, np.tile([[.8], [0.]], (1, 19)),
            np.tile([[.1], [.005]], (1, 19)), np.array([1, 0]), np.array([.05, .05]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = (root / "a/best.pth", root / "b/best.pth")
            for path, history in zip(paths, (ha, hb)):
                path.parent.mkdir()
                path.with_name("history.json").write_text(json.dumps(history))
            argv = ["evaluate_single_soup", "--checkpoint-a", str(paths[0]), "--checkpoint-b", str(paths[1]),
                    "--index", "unused", "--data", "unused", "--out", str(root / "soup")]
            sdk = mock.MagicMock()
            sdk.Experiment.return_value.url = "offline"
            sdk.Experiment.return_value.get_key.return_value = "offline-key"
            with mock.patch("sys.argv", argv), mock.patch.dict("sys.modules", comet_ml=sdk), \
                    mock.patch.dict("os.environ", COMET_API_KEY="synthetic", COMET_WORKSPACE="synthetic"), \
                    mock.patch("scripts.evaluate_single_soup.torch.load", side_effect=[a, b]), \
                    mock.patch("scripts.evaluate_single_soup.sha256", side_effect=["a" * 64, "b" * 64]), \
                    mock.patch("scripts.evaluate_single_soup.final_validation", return_value=val), \
                    mock.patch("scripts.evaluate_single_soup.make_source"), \
                    mock.patch("scripts.evaluate_single_soup.ManipulationDataset"), \
                    mock.patch("scripts.evaluate_single_soup.DataLoader"), \
                    mock.patch("scripts.evaluate_single_soup.frozen_model") as build, \
                    mock.patch("scripts.evaluate_single_soup.collect_val_stats", return_value=stats) as collect, \
                    mock.patch("builtins.print"):
                main()
            np.testing.assert_array_equal(collect.call_args.args[3], thresholds)
            torch.testing.assert_close(build.call_args.args[1]["weight"], torch.tensor([3.]))
            exported = torch.load(root / "soup/best.pth", weights_only=False)
            self.assertEqual(exported["best"], tune_thresholds(stats,
                cls_thresholds=np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99]),
                min_areas=np.array([0.]), neg_kinds=None))
            self.assertNotIn("keep_small_masks", exported["args"])
            self.assertNotIn("keep_small_masks", exported["posthoc"])
            self.assertEqual(exported["posthoc"]["parent_b_state"], "model")
            sdk.Experiment.return_value.set_name.assert_called_once_with("b4-warm-soup05")

    def test_mocked_maxvit_run_exports_ema_soup_full_grid_native_stats_and_fixed_small_policy(self):
        a, b, ha, hb = self.maxvit_parents()
        thresholds = np.unique(np.r_[np.round(np.arange(.05, .96, .05), 3), [.975, .99, .995, .999]])
        labels = np.r_[np.ones(1921), np.zeros(432)]
        val = pd.DataFrame(dict(group=[f"scene-{i % 156}" for i in range(2353)],
            img_path=[f"native-{i}.jpg" for i in range(2353)], source="ps", kind="stage2",
            area_frac=labels * .005, label=labels))
        stats = ValStats(thresholds, np.tile(labels[:, None] * .8, (1, 23)),
            np.tile((labels * .005)[:, None], (1, 23)), labels, np.full(2353, .05))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = (root / "control/best.pth", root / "v5/best.pth")
            for path, history in zip(paths, (ha, hb)):
                path.parent.mkdir()
                path.with_name("history.json").write_text(json.dumps(history))
            argv = ["evaluate_single_soup", "--checkpoint-a", str(paths[0]), "--checkpoint-b", str(paths[1]),
                    "--index", "unused", "--data", "unused", "--out", str(root / "soup"), "--keep-small-masks"]
            sdk = mock.MagicMock()
            sdk.Experiment.return_value.url = "offline"
            sdk.Experiment.return_value.get_key.return_value = "offline-key"
            with mock.patch("sys.argv", argv), mock.patch.dict("sys.modules", comet_ml=sdk), \
                    mock.patch.dict("os.environ", COMET_API_KEY="synthetic", COMET_WORKSPACE="synthetic"), \
                    mock.patch("scripts.evaluate_single_soup.torch.load", side_effect=[a, b]), \
                    mock.patch("scripts.evaluate_single_soup.sha256", side_effect=["a" * 64, "b" * 64]), \
                    mock.patch("scripts.evaluate_single_soup.final_validation", return_value=val), \
                    mock.patch("scripts.evaluate_single_soup.make_source"), \
                    mock.patch("scripts.evaluate_single_soup.ManipulationDataset") as dataset, \
                    mock.patch("scripts.evaluate_single_soup.DataLoader") as loader, \
                    mock.patch("scripts.evaluate_single_soup.frozen_model") as build, \
                    mock.patch("scripts.evaluate_single_soup.collect_val_stats", return_value=stats) as collect, \
                    mock.patch("builtins.print"):
                main()
            self.assertEqual(dataset.call_args.args[3].size, 576)
            self.assertFalse(dataset.call_args.args[3].train)
            self.assertFalse(loader.call_args.kwargs["shuffle"])
            np.testing.assert_array_equal(collect.call_args.args[3], thresholds)
            self.assertTrue(collect.call_args.kwargs["native_masks"])
            self.assertIs(collect.call_args.args[4], torch.bfloat16)
            self.assertIs(build.call_args.args[0], a)
            torch.testing.assert_close(build.call_args.args[1]["weight"], torch.tensor([3.]))
            sdk.Experiment.return_value.set_name.assert_called_once_with("maxvit-576-control-v5-core-soup05")
            sdk.Experiment.return_value.end.assert_called_once()
            self.assertTrue(all(value is False for key, value in sdk.Experiment.call_args.kwargs.items()
                                if key not in ("project_name", "workspace")))
            exported = torch.load(root / "soup/best.pth", weights_only=False)
            torch.testing.assert_close(exported["model"]["weight"], torch.tensor([3.]))
            self.assertIsNone(exported["ema"])
            self.assertTrue(exported["args"]["keep_small_masks"])
            self.assertNotIn("keep_small_masks", a["args"])
            self.assertEqual(exported["best"], tune_thresholds(stats,
                cls_thresholds=np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99]),
                min_areas=np.array([0.]), neg_kinds=None, keep_small_masks=True))
            self.assertEqual(exported["posthoc"]["baseline_initialization"]["parent_checkpoint_sha256"], MAXVIT_PARENT_SHA256)
            self.assertFalse(set(exported) & {"optimizer", "scheduler", "history"})
            with np.load(root / "soup/validation_stats.npz", allow_pickle=False) as arrays:
                for key in ("thresholds", "dice", "area", "label", "cls_prob"):
                    np.testing.assert_array_equal(arrays[key], getattr(stats, key))
                for key in ("group", "img_path", "source", "kind"):
                    np.testing.assert_array_equal(arrays[key], val[key])
                np.testing.assert_array_equal(arrays["gt_area_frac"], val["area_frac"])
            for name in ("best.json", "summary.json", "comet.json", "split.json"):
                self.assertTrue((root / "soup" / name).is_file())


if __name__ == "__main__":
    unittest.main()
