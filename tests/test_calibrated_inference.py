import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from aic import predict
from aic.engine import ValStats, aic_from_stats, expert_mask_thresholds, tune_expert_thresholds
from scripts import evaluate_final_experts as sweep
from scripts.audit_validation_inference import audit_cases


class FixedRgbRoutes(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.router = torch.nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            self.router.weight.zero_()
            self.router.weight[:, 0] = torch.tensor([-1., 1.])
        self.return_router_calls = []

    def forward(self, images, return_router=False):
        self.return_router_calls.append(return_router)
        logits = self.router(images.mean((2, 3)))
        outputs = (torch.zeros_like(images[:, :1]), torch.zeros(len(images), 1))
        return (*outputs, logits) if return_router else outputs


class FixedSmallMasks(FixedRgbRoutes):
    def forward(self, images, return_router=False):
        self.return_router_calls.append(return_router)
        strength = images[:, 0].mean((1, 2))
        counts = torch.where(strength < 0, 9, torch.where(strength < 1, 10, 11))
        masks = images.new_full((len(images), 1, 10, 100), -5)
        for i, count in enumerate(counts): masks[i].flatten()[:int(count)] = 5
        outputs = masks, images.new_zeros((len(images), 1))
        return (*outputs, self.router(images.mean((2, 3)))) if return_router else outputs


class CalibratedInferenceTest(unittest.TestCase):
    def maxvit_fixture(self):
        state = {"net.encoder.weight": torch.tensor([1.]), "net.decoder.weight": torch.tensor([2.]),
                 "extra_decoders.0.weight": torch.tensor([3.]), "net.segmentation_head.weight": torch.tensor([4.]),
                 "extra_segmentation_heads.0.weight": torch.tensor([5.]), "router.weight": torch.zeros(2, 1)}
        thresholds = np.r_[np.round(np.arange(.05, .96, .05), 3), .975, .99, .995, .999]
        labels, routes = np.r_[np.ones(1921), np.zeros(432)], np.arange(2353) % 2
        dice = np.tile((labels * .2)[:, None], (1, 23))
        dice[(labels == 1) & (routes == 0), 0] = .9
        dice[(labels == 1) & (routes == 1), 1] = .9
        stats = ValStats(thresholds, dice, np.tile((labels*.005)[:, None], (1, 23)), labels, np.full(2353, .1))
        low = ValStats(thresholds, np.tile((labels*.3)[:, None], (1, 23)), stats.area, labels, stats.cls_prob)
        best = {**aic_from_stats(stats, 0, 0., 0.), "threshold": .05, "cls_threshold": 0., "min_area": 0.}
        checkpoint = dict(epoch=6, ema=state, model={}, manifest_sha256=sweep.FROZEN_MANIFEST,
            amp_dtype="bfloat16", best=best, args=dict(encoder="tu-maxvit_tiny_tf_512.in1k", decoder="unet",
                size=576, epochs=6, num_experts=2, no_forensic_stem=False, encoder_normalization=True,
                forensic_fusion=True, decoder_channels=[64,32,16,8,8], positive_only_dice=True,
                channels_last=True, prepared_index=True, native_val=True, seed=42))
        history = [dict(epoch=i, aic=best["aic"] if i == 6 else .1) for i in range(1, 7)]
        val = pd.DataFrame(dict(group=[f"g{i%156}" for i in range(2353)],
            img_path=[f"image{i}.jpg" for i in range(2353)], label=labels, kind="src_neg",
            source="ps", area_frac=labels*.005, expert=1-routes))  # Deliberately opposite GT routes.
        return checkpoint, history, val, stats, low, routes

    def test_optin_parent_rejects_other_recipe_incomplete_posthoc_and_missing_ema(self):
        import copy
        parent, history, *_ = self.maxvit_fixture()
        sweep.validate_small_mask_parent(parent, history)
        for key, value in (("encoder", "resnet18"), ("size", 512), ("epochs", 5), ("num_experts", 1),
                           ("encoder_normalization", False), ("forensic_fusion", False), ("native_val", False),
                           ("decoder_channels", [128,64,32,16,8]), ("keep_small_masks", True), ("roi_policy", {}),
                           ("native_crop", True), ("v5_core_loss", True), ("channels_last", False)):
            bad = copy.deepcopy(parent); bad["args"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                sweep.validate_small_mask_parent(bad, history)
        for field, value in (("manifest_sha256", "other"), ("amp_dtype", "float16"), ("ema", None),
                             ("posthoc", {"recipe": "other"}), ("epoch", 5)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                sweep.validate_small_mask_parent({**parent, field: value}, history)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            sweep.validate_small_mask_parent(parent, history[:-1])
        for policy in sweep.POLICIES:
            best = {**parent["best"], "threshold_expert0": .05, "threshold_expert1": .1} if policy == "rgb_calibrated" else parent["best"]
            result = sweep.export_checkpoint(parent, policy, best, {"keep_small_masks": True})
            self.assertTrue(result["args"]["keep_small_masks"])
            self.assertEqual(result["args"]["num_experts"], 2 if policy.startswith("rgb_") else 1)
            self.assertIsNone(result["ema"])
        self.assertNotIn("keep_small_masks", parent["args"])

    def test_small_mask_sweep_replays_before_tuning_caches_four_passes_and_exports_one_calibrated_winner(self):
        for replay_fail in (False, True):
            with self.subTest(replay_fail=replay_fail), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                parent, history, val, stats, low, routes = self.maxvit_fixture()
                if replay_fail:
                    parent["best"]["aic"] += .01; history[-1]["aic"] += .01
                path = root / "parent.pth"; torch.save(parent, path)
                path.with_name("history.json").write_text(json.dumps(history))
                models = []
                def build(**kwargs):
                    model = torch.nn.Module(); model.router = torch.nn.Linear(1, 2, bias=False)
                    with torch.no_grad(): model.router.weight.copy_(torch.tensor([[1.], [-1.]]))
                    model.load_state_dict = mock.Mock(); model.to = mock.Mock(return_value=model)
                    models.append(model)
                    return model
                def collect(model, *args, **kwargs):
                    if kwargs["desc"] == "rgb_hard":
                        model.router(torch.from_numpy(np.where(routes == 0, 1., -1.).astype(np.float32))[:, None])
                        return stats
                    return low
                experiment = mock.Mock(url="offline"); experiment.get_key.return_value = "offline"
                sdk = mock.Mock(return_value=experiment)
                command = ["sweep", "--checkpoint", str(path), "--index", "unused", "--data", "unused",
                           "--out", str(root / "out"), "--num-workers", "0", "--keep-small-masks"]
                with mock.patch.object(sys, "argv", command), \
                        mock.patch.object(sweep.os, "environ", {"COMET_API_KEY": "synthetic", "COMET_WORKSPACE": "synthetic"}), \
                        mock.patch.dict(sys.modules, comet_ml=types.SimpleNamespace(Experiment=sdk)), \
                        mock.patch.object(sweep.torch.cuda, "is_available", return_value=True), \
                        mock.patch.object(sweep.torch.cuda, "empty_cache"), \
                        mock.patch.object(sweep, "final_validation", return_value=val), \
                        mock.patch.object(sweep, "make_source"), mock.patch.object(sweep, "ManipulationDataset", return_value=[{}]), \
                        mock.patch.object(sweep, "build_model", side_effect=build) as builder, \
                        mock.patch.object(sweep, "collect_val_stats", side_effect=collect) as collector, \
                        mock.patch.object(sweep, "tune_thresholds", wraps=sweep.tune_thresholds) as scalar, \
                        mock.patch.object(sweep, "tune_expert_thresholds", wraps=tune_expert_thresholds) as calibrated, \
                        mock.patch("builtins.print"):
                    if replay_fail:
                        with self.assertRaisesRegex(ValueError, "replay before tuning"): sweep.main()
                        scalar.assert_not_called(); calibrated.assert_not_called()
                        self.assertFalse((root / "out/best.pth").exists())
                    else:
                        sweep.main()
                        self.assertEqual(builder.call_count, 5); self.assertEqual(collector.call_count, 5)
                        self.assertTrue(builder.call_args_list[-1].kwargs["mean_experts"])
                        self.assertTrue(all(call.kwargs["keep_small_masks"] is True for call in scalar.call_args_list))
                        self.assertTrue(calibrated.call_args.kwargs["keep_small_masks"])
                        np.testing.assert_array_equal(calibrated.call_args.args[1], routes)
                        for call in scalar.call_args_list:
                            np.testing.assert_array_equal(call.kwargs["min_areas"], [0.])
                        winner = torch.load(root / "out/best.pth", weights_only=False)
                        self.assertEqual(winner["posthoc"]["policy"], "rgb_calibrated")
                        self.assertEqual(expert_mask_thresholds(winner["best"], 2), (.05, .1))
                        self.assertTrue(winner["args"]["keep_small_masks"]); self.assertIsNone(winner["ema"])
                        self.assertFalse(set(winner) & {"optimizer", "scheduler", "history"})
                        self.assertFalse((root / "out/winner.pth").exists())
                        for policy in (*sweep.POLICIES[:4], "probmean05"):
                            with np.load(root / f"out/{policy}_validation_stats.npz", allow_pickle=False) as arrays:
                                for key in ("label", "group", "img_path", "source"): np.testing.assert_array_equal(arrays[key], val[key])
                                if policy == "rgb_hard": np.testing.assert_array_equal(arrays["rgb_routes"], routes)
                        report = json.loads((root / "out/summary.json").read_text())
                        self.assertEqual(report["winner_checkpoint"], "best.pth")
                        self.assertEqual(len(report["results"]), 6)
                        self.assertEqual(report["original_reference"]["aic"], parent["best"]["aic"])
                        for name in ("best.json", "comet.json", "split.json", "comparison.json"): self.assertTrue((root / "out" / name).is_file())
                        self.assertTrue(all(value is False for key, value in sdk.call_args.kwargs.items() if key not in ("project_name", "workspace")))
                self.assertFalse(models[0].router._forward_hooks)
                experiment.end.assert_called_once()

    def test_optin_refuses_full_cpu_sweep_before_source_model_or_comet(self):
        parent, history, *_ = self.maxvit_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "parent.pth"
            torch.save(parent, path)
            path.with_name("history.json").write_text(json.dumps(history))
            command = ["sweep", "--checkpoint", str(path), "--index", "unused", "--data", "unused",
                       "--out", str(Path(temporary) / "out"), "--keep-small-masks"]
            with mock.patch.object(sys, "argv", command), \
                    mock.patch.object(sweep.os, "environ", {"COMET_API_KEY": "synthetic", "COMET_WORKSPACE": "synthetic"}), \
                    mock.patch.object(sweep.torch.cuda, "is_available", return_value=False), \
                    mock.patch.object(sweep, "make_source") as source, \
                    mock.patch.object(sweep, "build_model") as build, \
                    self.assertRaisesRegex(RuntimeError, "CUDA server"):
                sweep.main()
            source.assert_not_called(); build.assert_not_called()
            self.assertFalse((Path(temporary) / "out").exists())

    def test_saved_small_mask_policy_replays_scalar_and_rgb_routes_at_native_one_percent_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, value in (("small", 0), ("boundary", 128), ("large", 255)):
                Image.fromarray(np.full((10, 100, 3), value, np.uint8)).save(root / f"{name}.png")
            (root / "rows.csv").write_text("img_path\nsmall.png\nboundary.png\nlarge.png\n")
            for routed in (False, True):
                for flag, minimum in ((None, 0), (False, 0), (True, 0), (True, .0095)):
                    with self.subTest(routed=routed, flag=flag, minimum=minimum):
                        saved = dict(encoder="fixture", decoder="unet", no_forensic_stem=True, size=4,
                                     num_experts=2 if routed else 1)
                        if flag is not None: saved["keep_small_masks"] = flag
                        best = dict(threshold=.5, cls_threshold=.6, min_area=minimum)
                        if routed: best.update(threshold_expert0=.25, threshold_expert1=.75)
                        checkpoint = dict(args=saved, model=FixedSmallMasks().state_dict(), best=best)
                        path = root / "frozen.pth"; torch.save(checkpoint, path)
                        args = argparse.Namespace(checkpoint=path, threshold=None, cls_threshold=None, min_area=None,
                            use_ema=True, data=str(root), test_csv=root / "rows.csv", path_prefix="",
                            out=root / f"out-{routed}-{flag}-{minimum}", batch_size=3, num_workers=0, zip=False)
                        model = FixedSmallMasks()
                        with mock.patch.object(predict, "parse_args", return_value=args), \
                                mock.patch.object(predict.torch.cuda, "is_available", return_value=False), \
                                mock.patch.object(predict, "build_model", return_value=model): predict.main()
                        self.assertEqual(model.return_router_calls, [routed])
                        for name in ("small", "boundary", "large"):
                            mask = np.asarray(Image.open(args.out / f"predictions/{name}_pred.png"))
                            self.assertEqual(mask.shape, (10, 100))
                            self.assertEqual(np.count_nonzero(mask), 9 if flag is True and minimum == 0 and name == "small" else 0)
        for flag in (None, 0, 1, "True"):
            with mock.patch.object(predict, "parse_args", return_value=argparse.Namespace(checkpoint="unused")), \
                    mock.patch.object(predict.torch, "load", return_value={"args": {"keep_small_masks": flag}}), \
                    mock.patch.object(predict, "build_model") as build, self.assertRaisesRegex(ValueError, "bool"):
                predict.main()
            build.assert_not_called()

    def test_predict_replays_rgb_thresholds_at_batch1_and_batch2_and_keeps_shared_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, value, shape in (("dark.png", 0, (3, 5)), ("bright.png", 255, (7, 4))):
                Image.fromarray(np.full((*shape, 3), value, np.uint8)).save(root / name)
            (root / "rows.csv").write_text("img_path\ndark.png\nbright.png\n")
            checkpoint = dict(args=dict(encoder="fixture", decoder="unet", no_forensic_stem=True,
                                       num_experts=2, size=4), model=FixedRgbRoutes().state_dict(), ema=None,
                              best=dict(threshold=.25, threshold_expert0=.25, threshold_expert1=.75,
                                        cls_threshold=.2, min_area=0))
            for batch_size, gate, calibrated in ((1, .2, True), (2, .2, True), (2, .6, True), (2, .2, False)):
                with self.subTest(batch=batch_size, gate=gate, calibrated=calibrated):
                    best = {**checkpoint["best"], "cls_threshold": gate}
                    if not calibrated:
                        best = {key: value for key, value in best.items() if not key.startswith("threshold_expert")}
                    out = root / f"out-{batch_size}-{gate}-{calibrated}"
                    args = argparse.Namespace(checkpoint="unused", threshold=None, cls_threshold=None, min_area=None,
                        use_ema=True, data=str(root), test_csv=root / "rows.csv", path_prefix="", out=out,
                        batch_size=batch_size, num_workers=0, zip=False)
                    model = FixedRgbRoutes()
                    with mock.patch.object(predict, "parse_args", return_value=args), \
                            mock.patch.object(predict.torch, "load", return_value={**checkpoint, "best": best}), \
                            mock.patch.object(predict.torch.cuda, "is_available", return_value=False), \
                            mock.patch.object(predict, "build_model", return_value=model):
                        predict.main()
                    self.assertTrue(all(call == calibrated for call in model.return_router_calls))
                    for name, shape, expected in (("dark", (3, 5), 255 if gate < .5 else 0),
                                                  ("bright", (7, 4), 0 if calibrated or gate > .5 else 255)):
                        with Image.open(out / f"predictions/{name}_pred.png") as mask:
                            self.assertEqual(mask.mode, "L")
                            np.testing.assert_array_equal(np.asarray(mask), np.full(shape, expected, np.uint8))

    def test_calibrated_override_rejected_before_model_or_data_and_scalar_audit_rejects_policy(self):
        best = dict(threshold_expert0=.25, threshold_expert1=.75)
        cases = [(best, 2, .5), ({"threshold_expert0": .25}, 2, None), (best, 1, None),
                 ({**best, "threshold_expert1": float("nan")}, 2, None)]
        for policy, experts, override in cases:
            args = argparse.Namespace(checkpoint="unused", threshold=override)
            checkpoint = dict(args=dict(num_experts=experts), best=policy)
            with self.subTest(policy=policy, experts=experts, override=override), \
                    mock.patch.object(predict, "parse_args", return_value=args), \
                    mock.patch.object(predict.torch, "load", return_value=checkpoint), \
                    mock.patch.object(predict, "build_model") as builder, mock.patch.object(predict, "make_source") as source:
                with self.assertRaises(ValueError):
                    predict.main()
                builder.assert_not_called()
                source.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Unsupported expert thresholds"):
            audit_cases(None, None, None, "cpu", best, "unused")

    def test_sweep_uses_only_four_forwards_and_predicted_routes_with_hook_cleanup_on_error(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                state = {"net.encoder.weight": torch.tensor([1.]), "net.decoder.weight": torch.tensor([2.]),
                         "extra_decoders.0.weight": torch.tensor([3.]), "net.segmentation_head.weight": torch.tensor([4.]),
                         "extra_segmentation_heads.0.weight": torch.tensor([5.]), "router.weight": torch.zeros(2, 1)}
                checkpoint = dict(epoch=3, ema=state, model={}, manifest_sha256="fixed",
                    args=dict(num_experts=2, prepared_index=True, encoder="fixture", decoder="unet",
                              no_forensic_stem=True, size=2, seed=42))
                path = root / "parent.pth"
                torch.save(checkpoint, path)
                val = pd.DataFrame(dict(label=[1, 0, 1, 0], kind=["stage2_pos", "src_neg"] * 2,
                                        expert=[1, -1, 1, -1]))  # Deliberately different from RGB routes.
                stats = ValStats(np.array([.25, .75]), np.array([[.7, .9], [0, 0], [.6, .5], [0, 0]]),
                    np.array([[.3, .1], [.2, 0], [.4, .1], [.1, 0]]), val.label.to_numpy(), np.ones(4))
                models = []
                def build(**kwargs):
                    model = torch.nn.Module()
                    model.router = torch.nn.Linear(1, 2, bias=False)
                    with torch.no_grad():
                        model.router.weight.copy_(torch.tensor([[1.], [-1.]]))
                    model.load_state_dict = mock.Mock()
                    models.append(model)
                    return model
                def collect(model, *args, **kwargs):
                    if kwargs["desc"] == "rgb_hard":
                        model.router(torch.tensor([[1.], [-1.], [1.], [-1.]]))
                        if fail:
                            raise RuntimeError("synthetic collect failure")
                    return stats
                experiment = mock.Mock(url="synthetic-comet-url")
                experiment.get_key.return_value = "synthetic-key"
                command = ["sweep", "--checkpoint", str(path), "--index", "unused", "--data", "unused",
                           "--out", str(root / "out"), "--num-workers", "0", "--export-all"]
                with mock.patch.object(sys, "argv", command), \
                        mock.patch.object(sweep.os, "environ", {"COMET_API_KEY": "synthetic", "COMET_WORKSPACE": "synthetic"}), \
                        mock.patch.dict(sys.modules, comet_ml=types.SimpleNamespace(Experiment=mock.Mock(return_value=experiment))), \
                        mock.patch.object(sweep.torch.cuda, "is_available", return_value=False), \
                        mock.patch.object(sweep, "final_validation", return_value=val), \
                        mock.patch.object(sweep, "make_source"), \
                        mock.patch.object(sweep, "ManipulationDataset", return_value=[{}] * 4), \
                        mock.patch.object(sweep, "build_model", side_effect=build) as builder, \
                        mock.patch.object(sweep, "collect_val_stats", side_effect=collect) as collector, \
                        mock.patch.object(sweep, "tune_expert_thresholds", wraps=tune_expert_thresholds) as tuner:
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "synthetic collect failure"):
                            sweep.main()
                    else:
                        sweep.main()
                        self.assertEqual(builder.call_count, 4)
                        self.assertEqual(collector.call_count, 4)
                        self.assertEqual([call.kwargs["desc"] for call in collector.call_args_list], list(sweep.POLICIES[:4]))
                        self.assertIs(tuner.call_args.args[0], stats)
                        np.testing.assert_array_equal(tuner.call_args.args[1], [0, 1, 0, 1])
                        report = json.loads((root / "out/comparison.json").read_text())
                        self.assertEqual([record["policy"] for record in report["results"]], list(sweep.POLICIES))
                        self.assertIn("threshold_expert1", report["results"][-1])
                        self.assertTrue((root / "out/rgb_calibrated/best.pth").exists())
                self.assertFalse(models[0].router._forward_hooks)
                experiment.end.assert_called_once()


if __name__ == "__main__":
    unittest.main()
