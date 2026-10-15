import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from aic import predict, train
from aic.data import IMAGENET_MEAN, IMAGENET_STD
from aic.model import ForensicFeatures, build_model


class TinyEncoder(torch.nn.Conv2d):
    out_channels = (3, 4)

    def __init__(self):
        super().__init__(3, 4, 1)
        self.out_channels = (3, 4)

    def forward(self, image):
        return [image, super().forward(image)]


class TinyDecoder(torch.nn.Conv2d):
    def __init__(self, channels):
        super().__init__(4, channels, 1)

    def forward(self, features):
        return super().forward(features[-1])


class TinyUnet(torch.nn.Module):
    def __init__(self, decoder_channels, **kwargs):
        super().__init__()
        self.encoder = TinyEncoder()
        self.decoder = TinyDecoder(decoder_channels[-1])
        self.segmentation_head = torch.nn.Conv2d(decoder_channels[-1], 1, 1)
        self.classification_head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 1))

    def check_input_shape(self, image):
        pass

    def forward(self, image):
        features = self.encoder(image)
        return self.segmentation_head(self.decoder(features)), self.classification_head(features[-1])


class ForensicFusionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_zero_fusion_preserves_encoder_predictions_and_raw_branch_precedes_normalization(self):
        raw = torch.rand(2, 3, 16, 16)
        image = (raw - torch.as_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.as_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        with mock.patch("aic.model.smp.Unet", side_effect=TinyUnet), \
                mock.patch("aic.model.smp.encoders.hf_hub_download", side_effect=AssertionError("No download")):
            for normalized in (False, True):
                model = build_model(encoder="tu-maxvit_tiny_tf_512.in1k", encoder_weights=None,
                                    forensic_fusion=True, encoder_normalization=normalized).eval()
                captured = []
                hook = model.forensic.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0]))
                with torch.no_grad():
                    outputs = model(image, return_router=True)
                    expected_input = image * model.normalization_gain + model.normalization_bias if normalized else image
                    expected = model.net(expected_input)
                hook.remove()
                self.assertIsNone(model.stem)
                self.assertIsNone(outputs[2])
                for actual, reference in zip(outputs[:2], expected):
                    self.assertTrue(torch.equal(actual, reference))
                torch.testing.assert_close(captured[0], raw, rtol=0, atol=1e-7)
                self.assertFalse(any(key.startswith("raw_") for key in model.state_dict()))
            legacy = build_model(encoder="fixture", encoder_weights=None).eval()
            with torch.no_grad():
                for actual, reference in zip(legacy(image), legacy.net(legacy.stem(image))):
                    self.assertTrue(torch.equal(actual, reference))
            self.assertEqual(set(legacy.state_dict()), {"net." + k for k in legacy.net.state_dict()}
                             | {"stem." + k for k in legacy.stem.state_dict()})

    def test_stable_new_bayar_and_finite_independent_gradients_after_zero_fusion_opens(self):
        features = ForensicFeatures()
        weight = features.bayar.weight.detach().clone()
        self.assertTrue(torch.equal(weight[:, :, 2, 2], torch.zeros(3, 3)))
        weight[:, :, 2, 2] = 1 / 24
        self.assertTrue(torch.equal(weight, torch.full_like(weight, 1 / 24)))
        with mock.patch("aic.model.smp.Unet", side_effect=TinyUnet):
            model = build_model(encoder="fixture", encoder_weights=None, forensic_fusion=True).train()
        self.assertFalse({id(p) for p in model.forensic.parameters()} & {id(p) for p in model.net.encoder.parameters()})
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        image = torch.randn(2, 3, 16, 16)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            mask, cls = model(image)
            (mask.square().mean() + cls.square().mean()).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.forensic.parameters()))
            self.assertGreater(model.forensic_mix.weight.grad.abs().sum(), 0)
            if step:
                self.assertGreater(model.forensic.bayar.weight.grad.abs().sum(), 0)
                self.assertGreater(model.forensic.project[0].weight.grad.abs().sum(), 0)
            optimizer.step()

    def test_unsupported_combinations_fail_before_backbone_creation(self):
        for kwargs in (dict(decoder="fpn"), dict(num_experts=3), dict(use_forensic_stem=False)):
            with self.subTest(kwargs=kwargs), mock.patch("aic.model.smp.Unet") as constructor:
                with self.assertRaisesRegex(ValueError, "forensic_fusion requires"):
                    build_model(forensic_fusion=True, **kwargs)
                constructor.assert_not_called()

    def test_tu_encoder_size_override_and_slim_decoder_leave_legacy_kwargs_and_state_unchanged(self):
        widths = (64, 32, 16, 8, 8)
        with mock.patch("aic.model.smp.Unet", side_effect=TinyUnet) as constructor:
            slim = build_model(encoder="tu-maxvit_tiny_tf_512.in1k", encoder_weights=None,
                               forensic_fusion=True, decoder_channels=widths, img_size=576)
            self.assertEqual(constructor.call_args.kwargs["img_size"], 576)
            self.assertEqual(constructor.call_args.kwargs["decoder_channels"], widths)
            self.assertEqual(slim.forensic_mix.out_channels, widths[-1])
            for encoder, override in (("tu-maxvit_tiny_tf_512.in1k", None), ("fixture", 576)):
                with self.subTest(encoder=encoder):
                    torch.manual_seed(42)
                    legacy = build_model(encoder=encoder, encoder_weights=None)
                    torch.manual_seed(42)
                    explicit = build_model(encoder=encoder, encoder_weights=None, img_size=override)
                    self.assertNotIn("img_size", constructor.call_args.kwargs)
                    self.assertEqual(set(legacy.state_dict()), set(explicit.state_dict()))
                    for key, value in legacy.state_dict().items():
                        self.assertTrue(torch.equal(value, explicit.state_dict()[key]), key)

    def test_real_train_and_predict_with_tiny_backbone_save_and_replay_fusion_flag(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch("aic.model.smp.Unet", side_effect=TinyUnet) as constructor, \
                mock.patch("torch.cuda.is_available", return_value=False):
            root = Path(temporary)
            rows = []
            rng = np.random.default_rng(42)
            for i in range(6):
                Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(root / f"image{i}.png")
                positive = i % 2 == 0
                mask = np.zeros((16, 16), np.uint8)
                mask[4:12, 5:11] = 255
                if positive:
                    Image.fromarray(mask).save(root / f"mask{i}.png")
                stage = "stage1" if i < 2 else "stage2"
                rows.append(dict(img_path=f"image{i}.png", mask_path=f"mask{i}.png" if positive else "",
                    stage=stage, split="val" if i >= 4 else "train", group=f"scene{i}", label=int(positive),
                    recompress=0, source="ps", kind=f"{stage}_pos" if positive else "src_neg", area_frac=.2 if positive else 0))
            pd.DataFrame(rows).to_csv(root / "index.csv", index=False)
            command = ["train", "--data", str(root), "--index", str(root / "index.csv"), "--out", str(root / "run"),
                       "--prepared-index", "--native-val", "--encoder", "tu-maxvit_tiny_tf_512.in1k", "--encoder-weights", "none",
                       "--decoder-channels", "64", "32", "16", "8", "8",
                       "--forensic-fusion", "--size", "16", "--epochs", "1", "--batch-size", "2",
                       "--epoch-samples", "4", "--num-workers", "0", "--channels-last"]
            with mock.patch("sys.argv", command):
                train.main()
            path = root / "run/best.pth"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            self.assertTrue(checkpoint["args"]["forensic_fusion"])
            self.assertEqual(checkpoint["args"]["decoder_channels"], [64, 32, 16, 8, 8])
            self.assertEqual(constructor.call_args.kwargs["img_size"], 16)
            self.assertEqual(constructor.call_args.kwargs["decoder_channels"], (64, 32, 16, 8, 8))
            self.assertIn("forensic.bayar.weight", checkpoint["ema"])
            (root / "rows.csv").write_text("img_path\nimage4.png\nimage5.png\n")
            args = argparse.Namespace(checkpoint=path, threshold=None, cls_threshold=None, min_area=None, use_ema=True,
                data=str(root), test_csv=root / "rows.csv", path_prefix="", out=root / "predictions",
                batch_size=2, num_workers=0, zip=False)
            with mock.patch.object(predict, "parse_args", return_value=args), mock.patch.object(predict, "build_model", wraps=build_model) as builder:
                predict.main()
            self.assertTrue(builder.call_args.kwargs["forensic_fusion"])
            self.assertEqual(builder.call_args.kwargs["decoder_channels"], (64, 32, 16, 8, 8))
            self.assertEqual(builder.call_args.kwargs["img_size"], 16)
            for i in (4, 5):
                with Image.open(args.out / f"predictions/image{i}_pred.png") as image:
                    self.assertEqual(image.mode, "L")
                    self.assertEqual(image.size, (16, 16))
                    self.assertTrue(set(np.unique(np.asarray(image))).issubset({0, 255}))
            self.assertFalse(checkpoint["args"]["positive_only_dice"])
            self.assertFalse(checkpoint["args"]["v5_core_loss"])
            altered = {**checkpoint, "args": {**checkpoint["args"], "positive_only_dice": True}}
            positive_path = root / "positive-only.pth"
            torch.save(altered, positive_path)
            core_path = root / "v5-core.pth"
            torch.save({**checkpoint, "args": {**checkpoint["args"], "v5_core_loss": True}}, core_path)
            for source, override, error in ((path, ["--positive-only-dice"], "positive_only_dice"),
                    (positive_path, [], "positive_only_dice"),
                    (path, ["--v5-core-loss"], "v5_core_loss"),
                    (core_path, [], "v5_core_loss"),
                    (path, ["--decoder-channels", "256", "128", "64", "32", "16"], "decoder_channels")):
                original_bytes = source.read_bytes()
                with mock.patch("sys.argv", command + ["--resume", str(source)] + override), \
                        mock.patch.object(train, "train_one_epoch") as epoch, mock.patch.object(torch, "save") as save, \
                        mock.patch.object(torch.optim.AdamW, "load_state_dict") as optimizer_load:
                    with self.assertRaisesRegex(ValueError, error):
                        train.main()
                    epoch.assert_not_called()  # Optimizer updates only occur inside the epoch.
                    save.assert_not_called()
                    optimizer_load.assert_not_called()
                self.assertEqual(source.read_bytes(), original_bytes)
            parent_bytes = path.read_bytes()
            with mock.patch("sys.argv", command + ["--out", str(root / "warm-core"), "--init-from", str(path),
                    "--init-from-ema", "--positive-only-dice", "--v5-core-loss"]):
                train.main()
            warm = torch.load(root / "warm-core/best.pth", map_location="cpu", weights_only=False)
            self.assertTrue(warm["args"]["v5_core_loss"])
            self.assertTrue(warm["args"]["positive_only_dice"])
            self.assertEqual(warm["initialization"]["source_state"], "ema")
            self.assertIn("lovasz", warm["history"][0])
            self.assertIn("neg_area", warm["history"][0])
            self.assertEqual(path.read_bytes(), parent_bytes)


if __name__ == "__main__":
    unittest.main()
