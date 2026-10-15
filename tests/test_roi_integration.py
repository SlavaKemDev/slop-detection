import argparse
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from aic import predict
from aic.engine import EPS, ValStats, collect_val_stats
from aic.roi import ROI_POLICY, infer_native_roi
from scripts import evaluate_final_roi as roi
from scripts import audit_validation_inference as audit
from scripts.benchmark_final import benchmark


class TwoPassModel(torch.nn.Module):
    num_experts = 1

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.))
        self.calls = []

    def forward(self, images):
        size = images.shape[-1]
        self.calls.append(size)
        if tuple(images.shape) != (1, 3, size, size) or size not in (448, 640):
            raise AssertionError("Only448/640 batch1 forwards are permitted")
        positive = images.mean().item() > 0
        value = (2. if size == 640 else -2.) if positive else -4.
        cls = (torch.logit(torch.tensor(.8 if positive else .2)).item() if size == 448 else -8.)
        return (torch.full((1, 1, size, size), value) + self.weight,
                torch.tensor([[cls]]) + self.weight)


class RoiIntegrationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def parent(self):
        state = TwoPassModel().state_dict()
        return dict(args=dict(encoder="timm-efficientnet-b4", decoder="unet", size=768,
            no_forensic_stem=False, prepared_index=True, native_val=True, epochs=6,
            seed=42, channels_last=True), epoch=5, model=state, ema=copy.deepcopy(state),
            best=dict(aic=.7, threshold=.5, cls_threshold=.5, min_area=0.),
            manifest_sha256="fixed-manifest", amp_dtype="bfloat16", optimizer={"drop": True})

    def test_roi_native_small_mask_uses_saved_gate_policy_without_an_extra_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            Image.fromarray(np.zeros((10,100,3),np.uint8)).save(root/'image.png')
            (root/'rows.csv').write_text('img_path\nimage.png\n')
            probability=np.zeros((10,100),np.float32);probability.flat[:9]=1
            parent=self.parent()
            for flag in (None,False,True):
                checkpoint=roi.export_roi(parent,parent['ema'],parent['best'],{})
                if flag is not None:checkpoint['args']['keep_small_masks']=flag
                path=root/'best.pth';torch.save(checkpoint,path)
                args=argparse.Namespace(checkpoint=path,data=str(root),test_csv=root/'rows.csv',
                    out=root/str(flag),path_prefix='',batch_size=1,num_workers=0,use_ema=True,
                    threshold=None,cls_threshold=None,min_area=None,zip=False)
                model=TwoPassModel()
                with mock.patch.object(predict,'parse_args',return_value=args), \
                        mock.patch.object(predict.torch.cuda,'is_available',return_value=False), \
                        mock.patch.object(predict,'build_model',return_value=model), \
                        mock.patch.object(predict,'infer_native_roi',return_value=(probability,.2)) as native:
                    predict.main()
                self.assertEqual(native.call_count,1);self.assertEqual(model.calls,[])
                mask=np.asarray(Image.open(args.out/'predictions/image_pred.png'))
                self.assertEqual(np.count_nonzero(mask),9 if flag is True else 0)

    def test_native_callback_and_pickle_predict_match_without_a_third_forward(self):
        originals = [np.full((700, 800, 3), 255, np.uint8), np.zeros((17, 23, 3), np.uint8)]
        masks = [np.ones((350, 400), np.uint8), np.zeros((17, 23), np.uint8)]
        load_rgb = mock.Mock(side_effect=lambda idx: originals[idx])
        dataset = SimpleNamespace(_load_image=load_rgb, _load_mask=lambda idx, shape: masks[idx])
        class Loader(list):
            pass
        loader = Loader([dict(image=object(), mask=object(), index=torch.tensor([0, 1]), label=torch.tensor([1., 0.]),
                              native_hw=torch.tensor([[700, 800], [17, 23]]))])
        loader.dataset = dataset
        model = TwoPassModel()
        stats = collect_val_stats(model, loader, "cpu", np.array([.5, .9]), native_masks=True,
                                  native_predict=infer_native_roi, channels_last=True)
        self.assertEqual(load_rgb.call_args_list, [mock.call(0), mock.call(1)])
        self.assertEqual(model.calls, [448, 640, 448, 640])
        self.assertAlmostEqual(stats.area[0, 0], 640 * 640 / (700 * 800))
        np.testing.assert_array_equal(stats.area[:, 1], [0, 0])
        np.testing.assert_allclose(stats.cls_prob, [.8, .2], atol=1e-7)
        with self.assertRaisesRegex(ValueError, "native masks"):
            collect_val_stats(model, loader, "cpu", np.array([.5]), native_predict=infer_native_roi)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, image in enumerate(originals):
                Image.fromarray(image).save(root / f"image{i}.png")
            (root / "rows.csv").write_text("img_path\nimage0.png\nimage1.png\n")
            parent = self.parent()
            exported = roi.export_roi(parent, parent["ema"], parent["best"],
                                      dict(recipe="single_native_roi", epoch_semantics="parent anchor only"))
            torch.save(exported, root / "best.pth")
            args = argparse.Namespace(checkpoint=root / "best.pth", data=str(root), test_csv=root / "rows.csv",
                out=root / "predictions", path_prefix="", batch_size=1, num_workers=0, use_ema=True,
                threshold=None, cls_threshold=None, min_area=None, zip=True)
            restored = TwoPassModel()
            with mock.patch.object(predict, "parse_args", return_value=args), \
                    mock.patch.object(predict.torch.cuda, "is_available", return_value=False), \
                    mock.patch.object(predict, "build_model", return_value=restored) as builder, \
                    mock.patch.object(predict, "TestDataset", side_effect=AssertionError("Use original RGB")), \
                    mock.patch.object(predict, "DataLoader", side_effect=AssertionError("ROI is explicitly batch1")):
                predict.main()
            self.assertEqual(restored.calls, [448, 640, 448, 640])
            self.assertIsNone(builder.call_args.kwargs["encoder_weights"])
            self.assertTrue((root / "predictions.zip").is_file())
            for i, rgb in enumerate(originals):
                with Image.open(args.out / f"predictions/image{i}_pred.png") as image:
                    prediction = np.asarray(image) > 0
                    self.assertEqual(image.mode, "L")
                    self.assertEqual(image.size, (rgb.shape[1], rgb.shape[0]))
                    self.assertTrue(set(np.unique(image)).issubset({0, 255}))
                self.assertEqual(prediction.mean(), stats.area[i, 0])
                gt = cv2.resize(masks[i], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
                dice = 2 * (prediction & gt).sum() / (prediction.sum() + gt.sum() + EPS)
                self.assertEqual(dice, stats.dice[i, 0])
            self.assertNotIn("roi_policy", parent["args"])
            self.assertIsNone(exported["ema"])
            self.assertEqual(exported["epoch"], parent["epoch"])
            self.assertFalse(set(exported) & {"optimizer", "scheduler", "scaler", "history"})

    def test_predict_policy_and_batch_guards_fail_before_model_or_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = self.parent()
            exported = roi.export_roi(parent, parent["ema"], parent["best"], {})
            for policy, batch in (({**ROI_POLICY, "version": 2}, 1), (ROI_POLICY, 2)):
                checkpoint = {**exported, "args": {**exported["args"], "roi_policy": policy}}
                torch.save(checkpoint, root / "best.pth")
                args = argparse.Namespace(checkpoint=root / "best.pth", batch_size=batch)
                with mock.patch.object(predict, "parse_args", return_value=args), \
                        mock.patch.object(predict, "build_model") as builder, \
                        mock.patch.object(predict, "make_source") as source, self.assertRaises(ValueError):
                    predict.main()
                builder.assert_not_called()
                source.assert_not_called()
            argv = ["audit", "--checkpoint", "unused", "--index", "unused", "--data", "unused", "--out", str(root / "audit")]
            with mock.patch("sys.argv", argv), \
                    mock.patch.dict("os.environ", COMET_API_KEY="synthetic", COMET_WORKSPACE="synthetic"), \
                    mock.patch.object(audit.torch, "load", return_value=exported), \
                    mock.patch.object(audit, "build_model") as builder, self.assertRaisesRegex(ValueError, "Unsupported ROI"):
                audit.main()
            builder.assert_not_called()

    def test_benchmark_accounts_for_both_passes_and_uses_native_roi_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in (("edited.png", 255), ("clean.png", 0)):
                Image.fromarray(np.full((31, 47, 3), value, np.uint8)).save(root / name)
            manifest = root / "index.csv"
            pd.DataFrame([dict(img_path=name, label=label, stage="stage2", split="val", group="heldout")
                          for name, label in (("edited.png", 1), ("clean.png", 0))]).to_csv(manifest, index=False)
            parent = self.parent()
            parent["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            exported = roi.export_roi(parent, parent["ema"], parent["best"], {})
            args = argparse.Namespace(checkpoint=root / "best.pth", data=str(root), index=manifest,
                                      out=root / "benchmark.json", device="cpu")
            model = TwoPassModel()
            with mock.patch("scripts.benchmark_final.build_model", return_value=model), \
                    mock.patch("scripts.benchmark_final.strict_gflops", side_effect=[28.592857664, 58.346280512]) as profile, \
                    mock.patch("scripts.benchmark_final.TestDataset", side_effect=AssertionError("Use original RGB")):
                report = benchmark(args, exported)
            self.assertEqual([call.args[1] for call in profile.call_args_list], [448, 640])
            self.assertEqual(report["strict_gflops_by_expert"], [86.939138176])
            self.assertEqual(report["strict_gflops_roi_passes"], [28.592857664, 58.346280512])
            self.assertEqual(model.calls, [448, 640] * 5)  # Three warmups and two measured RGBs.
            self.assertEqual(report["model"]["roi_policy"], ROI_POLICY)
            self.assertIsNone(report["calibration"]["h100_80gb_full_p95_le50ms"])
            self.assertIn("roi_inference", report["latency"])

    def test_fixed_parent_guards_and_mocked_val_export_keep_aligned_stats(self):
        parent = self.parent()
        history = [dict(epoch=i, aic=.7 if i == 5 else .6) for i in range(1, 7)]
        roi.validate_roi_parent(parent, history, roi.PARENT_SHA256)
        for digest, checkpoint, records in (("wrong", parent, history),
                (roi.PARENT_SHA256, {**parent, "ema": None}, history),
                (roi.PARENT_SHA256, parent, history[:-1])):
            with self.assertRaises(ValueError):
                roi.validate_roi_parent(checkpoint, records, digest)
        self.assertEqual(len(roi.MASK_THRESHOLDS), 23)
        np.testing.assert_array_equal(roi.MASK_THRESHOLDS[-5:], [.95, .975, .99, .995, .999])
        val = pd.DataFrame(dict(group=["g", "g"], img_path=["edit.png", "clean.png"],
            kind=["stage2_pos", "src_neg"], source=["ps", "ps"], area_frac=[.01, 0.]))
        stats = ValStats(roi.MASK_THRESHOLDS, np.tile([[.7], [0.]], (1, 23)),
            np.tile([[.01], [0.]], (1, 23)), np.array([1, 0]), np.ones(2))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "best.pth"
            path.write_bytes(b"mocked checkpoint header")
            (root / "history.json").write_text(json.dumps(history))
            argv = ["roi", "--checkpoint", str(path), "--data", "unused", "--index", "unused", "--out", str(root / "roi")]
            sdk = mock.MagicMock()
            sdk.Experiment.return_value.url = "offline-roi"
            sdk.Experiment.return_value.get_key.return_value = "offline-key"
            with mock.patch("sys.argv", argv), mock.patch.dict("sys.modules", comet_ml=sdk), \
                    mock.patch.dict("os.environ", COMET_API_KEY="synthetic", COMET_WORKSPACE="synthetic"), \
                    mock.patch.object(roi, "sha256", return_value=roi.PARENT_SHA256), \
                    mock.patch.object(roi.torch, "load", return_value=parent), \
                    mock.patch.object(roi, "final_validation", return_value=val), \
                    mock.patch.object(roi, "make_source"), mock.patch.object(roi, "ManipulationDataset"), \
                    mock.patch.object(roi, "DataLoader") as loader, mock.patch.object(roi, "frozen_model") as builder, \
                    mock.patch.object(roi, "collect_val_stats", return_value=stats) as collect, mock.patch("builtins.print"):
                roi.main()
            self.assertEqual(loader.call_args.kwargs["batch_size"], 1)
            self.assertIs(builder.call_args.args[1], parent["ema"])
            self.assertIs(collect.call_args.kwargs["native_predict"], infer_native_roi)
            self.assertTrue(collect.call_args.kwargs["native_masks"])
            with np.load(root / "roi/validation_stats.npz", allow_pickle=False) as arrays:
                for key in ("thresholds", "dice", "area", "label", "cls_prob"):
                    np.testing.assert_array_equal(arrays[key], getattr(stats, key))
                for key in ("group", "img_path", "source", "kind"):
                    np.testing.assert_array_equal(arrays[key], val[key])
                np.testing.assert_array_equal(arrays["gt_area_frac"], val["area_frac"])
            exported = torch.load(root / "roi/best.pth", weights_only=False)
            self.assertEqual(exported["args"]["roi_policy"], ROI_POLICY)
            self.assertTrue(torch.equal(exported["model"]["weight"], parent["ema"]["weight"]))
            summary = json.loads((root / "roi/summary.json").read_text())
            self.assertEqual(summary["parent_saved_best"], parent["best"])
            self.assertIn("not a paired", summary["reference_semantics"])
            self.assertFalse(summary["test_accessed"])
            sdk.Experiment.return_value.end.assert_called_once()
            with mock.patch("sys.argv", argv), mock.patch.object(roi.torch, "load") as load, self.assertRaises(FileExistsError):
                roi.main()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
