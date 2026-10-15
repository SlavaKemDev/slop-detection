import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from scripts.benchmark_final import benchmark


class TinyRouted(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 2
        self.conv = torch.nn.Conv2d(3, 1, 1)
        self.router = torch.nn.Linear(3, 2)
        self.heads = torch.nn.Parameter(torch.zeros(2))
        self.cls = torch.nn.Linear(3, 1)

    def forward(self, images, expert_index=None, return_router=False):
        pooled = images.mean((2, 3))
        route_logits = self.router(pooled)
        routes = route_logits.argmax(1) if expert_index is None else expert_index
        outputs = (self.conv(images) + self.heads[routes][:, None, None, None], self.cls(pooled))
        return (*outputs, route_logits) if return_router else outputs


class BenchmarkSmokeTest(unittest.TestCase):
    def test_small_mask_policy_is_measured_and_recorded_without_extra_model_forward(self):
        class FixedMask(torch.nn.Module):
            num_experts=1
            def __init__(self):super().__init__();self.calls=0
            def forward(self,images):
                self.calls+=1
                count=9 if images.mean()<0 else 10
                mask=images.new_full((1,1,10,100),-5);mask.flatten()[:count]=5
                return mask,images.new_zeros((1,1))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,value in (('small.png',0),('boundary.png',255)):
                Image.fromarray(np.full((10,100,3),value,np.uint8)).save(root/name)
            index=root/'index.csv'
            pd.DataFrame([dict(img_path=name,label=label,stage='stage2',split='val',group='heldout')
                for name,label in (('small.png',1),('boundary.png',0))]).to_csv(index,index=False)
            args=argparse.Namespace(checkpoint=root/'frozen.pth',data=str(root),index=index,out=root/'report.json',device='cpu')
            for flag in (None,False,True):
                saved=dict(encoder='fixture',decoder='unet',size=4,no_forensic_stem=True)
                if flag is not None:saved['keep_small_masks']=flag
                checkpoint=dict(args=saved,model={},best=dict(threshold=.5,cls_threshold=.6,min_area=0),
                    manifest_sha256=hashlib.sha256(index.read_bytes()).hexdigest())
                model=FixedMask()
                with mock.patch('scripts.benchmark_final.build_model',return_value=model), \
                        mock.patch('scripts.benchmark_final.strict_gflops',return_value=1.):
                    report=benchmark(args,checkpoint)
                self.assertEqual(model.calls,5)
                self.assertEqual([s['predicted_area'] for s in report['samples']],[.009,0.] if flag is True else [0.,0.])
                self.assertEqual(report['model'].get('keep_small_masks'),True if flag is True else None)
            with mock.patch('scripts.benchmark_final.build_model') as build,self.assertRaisesRegex(ValueError,'bool'):
                benchmark(args,{**checkpoint,'args':{**saved,'keep_small_masks':1}})
            build.assert_not_called()

    def test_offline_cpu_measures_native_png_and_never_claims_h100(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, shape in (("edited.jpg", (61, 75)), ("original.jpg", (83, 69))):
                Image.fromarray(np.zeros((*shape, 3), np.uint8)).save(root / name)
            manifest = root / "index.csv"
            pd.DataFrame([
                dict(img_path="edited.jpg", label=1, stage="stage2", split="val", group="heldout"),
                dict(img_path="original.jpg", label=0, stage="stage2", split="val", group="heldout"),
                dict(img_path="must_not_read.jpg", label=1, stage="stage2", split="train", group="train"),
            ]).to_csv(manifest, index=False)
            model = TinyRouted()
            raw = {key: torch.full_like(value, 8) for key, value in model.state_dict().items()}
            ema = {key: torch.zeros_like(value) for key, value in model.state_dict().items()}
            checkpoint_path = root / "fixture.pth"
            torch.save(dict(args=dict(encoder="resnet18", decoder="unet", size=32,
                                      no_forensic_stem=True, num_experts=2, channels_last=True, encoder_normalization=True),
                            model=raw, ema=ema, amp_dtype="bfloat16",
                            best=dict(threshold=.4, cls_threshold=.6, min_area=.0005),
                            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()), checkpoint_path)
            args = argparse.Namespace(checkpoint=checkpoint_path, data=str(root), index=manifest,
                                      out=root / "report.json", device="cpu")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            with mock.patch("scripts.benchmark_final.build_model", return_value=TinyRouted()) as builder:
                report = benchmark(args, checkpoint)
            self.assertIsNone(builder.call_args.kwargs["encoder_weights"])
            self.assertTrue(builder.call_args.kwargs["encoder_normalization"])
            self.assertEqual(builder.call_args.kwargs["decoder_channels"], (256, 128, 64, 32, 16))
            self.assertIsNone(builder.call_args.kwargs["img_size"])
            self.assertEqual(report["samples_count"], 2)
            self.assertEqual(report["warmups"], 3)
            self.assertTrue(report["model"]["use_ema"])
            self.assertTrue(report["model"]["channels_last"])
            self.assertTrue(report["model"]["encoder_normalization"])
            self.assertEqual(report["model"]["decoder_channels"], [256, 128, 64, 32, 16])
            self.assertFalse(report["hardware"]["h100_80gb"])
            self.assertIsNone(report["calibration"]["h100_80gb_full_p95_le50ms"])
            self.assertEqual([(r["height"], r["width"]) for r in report["samples"]], [(61, 75), (83, 69)])
            self.assertTrue(all(r["predicted_area"] == 0 for r in report["samples"]))
            self.assertEqual(len(report["strict_gflops_by_expert"]), 2)
            self.assertTrue(0 < report["strict_gflops_max"] < 100)
            self.assertGreater(report["latency"]["full"]["p95_ms"], 0)
            self.assertEqual(json.loads(args.out.read_text())["manifest_sha256"], checkpoint["manifest_sha256"])
            manifest.write_text(manifest.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "exact fixed training manifest"):
                benchmark(args, checkpoint)

    def test_cpu_rgb_routes_apply_distinct_saved_thresholds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in (("dark.png", 0), ("bright.png", 255)):
                Image.fromarray(np.full((7, 5, 3), value, np.uint8)).save(root / name)
            manifest = root / "index.csv"
            pd.DataFrame([dict(img_path=name, label=label, stage="stage2", split="val", group="heldout")
                          for name, label in (("dark.png", 1), ("bright.png", 0))]).to_csv(manifest, index=False)
            model = TinyRouted()
            state = {key: torch.zeros_like(value) for key, value in model.state_dict().items()}
            state["router.weight"][:, 0] = torch.tensor([-1., 1.])
            checkpoint = dict(args=dict(encoder="fixture", decoder="unet", size=8, no_forensic_stem=True,
                                       num_experts=2), model=state, ema=None,
                              best=dict(threshold=.25, threshold_expert0=.25, threshold_expert1=.75,
                                        cls_threshold=.2, min_area=0),
                              manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            args = argparse.Namespace(checkpoint=root / "unused.pth", data=str(root), index=manifest,
                                      out=root / "report.json", device="cpu")
            with mock.patch("scripts.benchmark_final.build_model", return_value=TinyRouted()):
                report = benchmark(args, checkpoint)
            self.assertEqual([sample["predicted_area"] for sample in report["samples"]], [1., 0.])
            self.assertEqual(report["model"]["threshold_expert0"], .25)
            self.assertEqual(report["model"]["threshold_expert1"], .75)
            self.assertIsNone(report["calibration"]["h100_80gb_full_p95_le50ms"])
            with mock.patch("scripts.benchmark_final.build_model") as builder:
                with self.assertRaisesRegex(ValueError, "Both"):
                    benchmark(args, {**checkpoint, "best": {"threshold_expert0": .25}})
                builder.assert_not_called()


if __name__ == "__main__":
    unittest.main()
