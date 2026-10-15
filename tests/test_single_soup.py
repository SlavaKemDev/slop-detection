import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from scripts.evaluate_single_soup import average_state, export_soup, main, validate_parents


class SingleSoupTest(unittest.TestCase):
    def parents(self):
        a = dict(args=dict(encoder="timm-efficientnet-b4", decoder="unet", size=768,
                          no_forensic_stem=False, num_experts=1, prepared_index=True, native_val=True,
                          epochs=2, seed=42, channels_last=True),
                 epoch=2, best=dict(aic=.7), manifest_sha256="fixed-manifest", amp_dtype="bfloat16",
                 initialization=dict(parent_checkpoint_sha256="a" * 64, parent_epoch=8, source_state="ema"))
        history = [dict(epoch=1, aic=.6), dict(epoch=2, aic=.7)]
        return a, copy.deepcopy(a), history, copy.deepcopy(history)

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


if __name__ == "__main__":
    unittest.main()
