import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from aic.model import build_model
from scripts.evaluate_final_experts import POLICIES, convert_expert_state, export_checkpoint, export_policy_run, final_validation, select_winner


class ExpertExportTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.kwargs = dict(encoder="resnet18", encoder_weights=None, use_forensic_stem=False,
                           decoder_channels=(64, 32, 16, 8, 8))

    def test_converted_head1_matches_forced_rgb_forward_and_predict_checkpoint_loading(self):
        routed = build_model(**self.kwargs, num_experts=2).eval()
        with torch.no_grad():
            routed.extra_segmentation_heads[0][0].bias.fill_(0.7)
        parent = dict(epoch=3, model={}, ema=routed.state_dict(), manifest_sha256="manifest",
                      args=dict(encoder="resnet18", decoder="unet", no_forensic_stem=True,
                                num_experts=2, size=64, decoder_channels=[64, 32, 16, 8, 8]), amp_dtype="bfloat16",
                      optimizer={"must": "drop"}, scheduler={}, scaler={})
        best = dict(aic=0.6, threshold=0.45, cls_threshold=0.2, min_area=0.0)
        exported = export_checkpoint(parent, "head1", best, {"parent_checkpoint_sha256": "parent"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "winner.pth"
            torch.save(exported, path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        saved = checkpoint["args"]
        model = build_model(encoder=saved["encoder"], decoder=saved["decoder"], encoder_weights=None,
                            use_forensic_stem=not saved["no_forensic_stem"], num_experts=saved["num_experts"],
                            decoder_channels=tuple(saved["decoder_channels"])).eval()
        model.load_state_dict(checkpoint["ema"] or checkpoint["model"])
        image = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            expected = routed(image, expert_index=torch.ones(2, dtype=torch.long))
            actual = model(image)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right)
        self.assertEqual(saved["num_experts"], 1)
        self.assertEqual(saved["decoder_channels"], [64, 32, 16, 8, 8])
        self.assertIsNone(checkpoint["ema"])
        self.assertEqual(checkpoint["best"], best)
        self.assertEqual(checkpoint["amp_dtype"], "bfloat16")
        self.assertEqual(checkpoint["posthoc"]["source_state"], "ema")
        self.assertFalse(set(checkpoint) & {"optimizer", "scheduler", "scaler"})
        self.assertFalse(any(k.startswith(("router.", "extra_")) for k in checkpoint["model"]))
        hard = export_checkpoint(parent, "rgb_hard", best, {})
        self.assertEqual(hard["args"]["num_experts"], 2)
        self.assertEqual(set(hard["model"]), set(parent["ema"]))
        calibrated_best = {**best, "threshold_expert0": best["threshold"], "threshold_expert1": .8}
        calibrated = export_checkpoint(parent, "rgb_calibrated", calibrated_best, {})
        self.assertEqual(calibrated["args"]["num_experts"], 2)
        self.assertEqual(calibrated["best"], calibrated_best)
        self.assertEqual(set(calibrated["model"]), set(parent["ema"]))
        for key in parent["ema"]:
            self.assertTrue(torch.equal(calibrated["model"][key], parent["ema"][key]))
        with self.assertRaisesRegex(ValueError, "requires both"):
            export_checkpoint(parent, "rgb_calibrated", best, {})
        with self.assertRaisesRegex(ValueError, "single-head policy"):
            convert_expert_state(parent["ema"], "rgb_calibrated")

    def test_soup_averages_decoder_head_bn_floats_keeps_common_weights_and_integer_counter(self):
        state = {"net.encoder.weight": torch.tensor([9.0]),
                 "net.classification_head.weight": torch.tensor([7.0]),
                 "net.decoder.bn.running_mean": torch.tensor([2.0]),
                 "extra_decoders.0.bn.running_mean": torch.tensor([6.0]),
                 "net.decoder.bn.running_var": torch.tensor([3.0]),
                 "extra_decoders.0.bn.running_var": torch.tensor([9.0]),
                 "net.decoder.bn.num_batches_tracked": torch.tensor(3),
                 "extra_decoders.0.bn.num_batches_tracked": torch.tensor(10),
                 "net.segmentation_head.weight": torch.tensor([4.0]),
                 "extra_segmentation_heads.0.weight": torch.tensor([8.0]),
                 "router.weight": torch.tensor([0.0])}
        result = convert_expert_state(state, "soup05")
        self.assertEqual(result["net.decoder.bn.running_mean"].item(), 4)
        self.assertEqual(result["net.decoder.bn.running_var"].item(), 6)
        self.assertEqual(result["net.decoder.bn.num_batches_tracked"].item(), 3)
        self.assertEqual(result["net.segmentation_head.weight"].item(), 6)
        self.assertEqual(result["net.encoder.weight"].item(), 9)
        self.assertEqual(result["net.classification_head.weight"].item(), 7)
        self.assertEqual(state["net.segmentation_head.weight"].item(), 4)
        self.assertEqual(set(convert_expert_state(state, "head0")), set(result))
        self.assertEqual(convert_expert_state(state, "head1")["net.decoder.bn.num_batches_tracked"].item(), 10)
        with self.assertRaises(ValueError):
            convert_expert_state(state, "gt_route")

    def test_validation_uses_exact_manifest_only_final_val_and_preserves_native_labels(self):
        rows = [dict(img_path=f"image{i}", mask_path="mask" if label else "", group=f"g{i}",
                     split=split, stage=stage, label=label, source="flux1dev", recompress=0, kind="edit")
                for i, (stage, split, label) in enumerate([
                    ("stage1", "val", 1), ("stage2", "train", 1),
                    ("stage2", "val", 1), ("stage2", "val", 0)])]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            checkpoint = {"manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "args": {}}
            val = final_validation(path, checkpoint)
            self.assertEqual(val["img_path"].tolist(), ["image2", "image3"])
            self.assertEqual(val["label"].tolist(), [1, 0])
            self.assertEqual(val["expert"].tolist(), [1, -1])
            self.assertIsNone(val.loc[1, "mask_path"])
            with self.assertRaisesRegex(ValueError, "SHA256"):
                final_validation(path, {"manifest_sha256": "wrong"})

    def test_baseline_wins_ties_and_higher_aic_so_losing_experts_are_not_exported(self):
        results = [dict(policy="rgb_hard", aic=0.65), dict(policy="soup05", aic=0.7)]
        self.assertEqual(select_winner(results)["policy"], "soup05")
        self.assertEqual(select_winner(results, {"aic": 0.68})["policy"], "soup05")
        for baseline_score in (0.7, 0.8):
            self.assertEqual(select_winner(results, {"aic": baseline_score})["policy"], "baseline")

    def test_all_policy_run_exports_keep_state_thresholds_manifest_and_comet_without_overwrite(self):
        state = {"net.encoder.weight": torch.tensor([9.0]),
                 "net.classification_head.weight": torch.tensor([7.0]),
                 "net.decoder.weight": torch.tensor([2.0]),
                 "extra_decoders.0.weight": torch.tensor([6.0]),
                 "net.segmentation_head.weight": torch.tensor([4.0]),
                 "extra_segmentation_heads.0.weight": torch.tensor([8.0]),
                 "router.weight": torch.tensor([3.0])}
        parent = {"epoch": 8, "model": {key: value + 100 for key, value in state.items()}, "ema": state,
                  "args": {"num_experts": 2, "encoder_normalization": True}, "manifest_sha256": "same-manifest", "amp_dtype": "bfloat16"}
        best = {"aic": 0.6, "threshold": 0.9, "cls_threshold": 0.3, "min_area": 0.0}
        metadata = {"stage2_val_rows": 2353, "parent_checkpoint_sha256": "parent-checkpoint"}
        comet = {"url": "https://www.comet.com/example/policy-sweep", "key": "shared-sweep-key"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for policy in POLICIES:
                policy_best = ({**best, "threshold_expert0": .9, "threshold_expert1": .7}
                               if policy == "rgb_calibrated" else best)
                run = export_policy_run(parent, policy, policy_best, metadata, root, comet)
                exported = torch.load(run / "best.pth", map_location="cpu", weights_only=False)
                self.assertEqual(exported["posthoc"]["policy"], policy)
                self.assertEqual(exported["posthoc"]["source_state"], "ema")
                self.assertEqual(exported["best"], policy_best)
                self.assertEqual(exported["amp_dtype"], "bfloat16")
                self.assertEqual(exported["model"]["net.encoder.weight"].item(), 9)
                expected = {"rgb_hard": 2, "head0": 2, "head1": 6, "soup05": 4, "rgb_calibrated": 2}[policy]
                self.assertEqual(exported["model"]["net.decoder.weight"].item(), expected)
                self.assertEqual(exported["args"]["num_experts"], 2 if policy in ("rgb_hard", "rgb_calibrated") else 1)
                self.assertTrue(exported["args"]["encoder_normalization"])
                self.assertEqual(json.loads((run / "best.json").read_text()), policy_best)
                self.assertEqual(json.loads((run / "split.json").read_text()),
                                 {"manifest_sha256": "same-manifest", "val_rows": 2353})
                self.assertEqual(json.loads((run / "comet.json").read_text()), comet)
                before = (run / "best.pth").read_bytes()
                with self.assertRaises(FileExistsError):
                    export_policy_run(parent, policy, {**best, "threshold": 0.2}, metadata, root, comet)
                self.assertEqual((run / "best.pth").read_bytes(), before)
            self.assertEqual({path.name for path in root.iterdir()}, set(POLICIES))
            self.assertEqual(select_winner([{"policy": p, **best} for p in POLICIES], {"aic": 0.7})["policy"], "baseline")


if __name__ == "__main__":
    unittest.main()
