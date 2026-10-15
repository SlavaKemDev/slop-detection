import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from aic.data import IMAGENET_MEAN, IMAGENET_STD
from aic.model import build_model
from aic.predict import main as predict
from aic.train import parse_args


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, image):
        return image[:, :1] * self.weight, image.mean((1, 2, 3)).view(-1, 1)


class EncoderNormalizationTest(unittest.TestCase):
    def test_opt_in_matches_tf_rgb_before_stem_and_legacy_is_exact_identity(self):
        rgb = torch.tensor([0., .25, .5, 1.]).view(1, 1, 2, 2).expand(1, 3, 2, 2)
        mean = torch.as_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.as_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        image = (rgb - mean) / std
        with mock.patch("aic.model.smp.Unet", side_effect=lambda **kwargs: TinyNet()) as constructor, \
                mock.patch("aic.model.smp.encoders.hf_hub_download", side_effect=AssertionError("No download")):
            for stem in (False, True):
                options = dict(encoder="tu-maxvit_tiny_tf_512.in1k", encoder_weights=None, use_forensic_stem=stem)
                legacy = build_model(**options).eval()
                opt_in = build_model(**options, encoder_normalization=True).eval()
                keys = set(legacy.state_dict())
                self.assertEqual(set(opt_in.state_dict()), keys)
                opt_in.load_state_dict(legacy.state_dict(), strict=True)
                for model in (legacy, opt_in):
                    captured = []
                    handle = (model.stem or model.net).register_forward_pre_hook(
                        lambda module, inputs: captured.append(inputs[0]))
                    with torch.no_grad():
                        model(image)
                    handle.remove()
                    if model.encoder_normalization:
                        torch.testing.assert_close(captured[0], (rgb - .5) / .5, rtol=0, atol=2e-7)
                    else:
                        self.assertIs(captured[0], image)
                        self.assertTrue(torch.equal(captured[0], image))
                        self.assertFalse(any(name.startswith("normalization_") for name, _ in model.named_buffers()))
                self.assertFalse(any(name.startswith("normalization_") for name in opt_in.state_dict()))
            self.assertTrue(all(call.kwargs["encoder_weights"] is None for call in constructor.call_args_list))
            # Ordinary SMP helper may fetch HF config: static registry must suffice.
            with mock.patch("aic.model.smp.encoders.get_preprocessing_params", side_effect=AssertionError("No helper fetch")):
                build_model(encoder="resnet18", encoder_weights=None, use_forensic_stem=False, encoder_normalization=True)

    def test_saved_flag_replays_in_predict_and_missing_flag_preserves_legacy(self):
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch("aic.model.smp.Unet", side_effect=lambda **kwargs: TinyNet()), \
                mock.patch("aic.model.smp.encoders.hf_hub_download", side_effect=AssertionError("No download")), \
                mock.patch("aic.predict.torch.cuda.is_available", return_value=False):
            root = Path(temporary)
            Image.fromarray(np.full((3, 5, 3), 192, np.uint8)).save(root / "fixture.png")
            (root / "rows.csv").write_text("img_path\nfixture.png\n")
            for enabled in (False, True):
                with mock.patch("sys.argv", ["train", "--data", "unused", "--index", "unused"]
                                + (["--encoder-normalization"] if enabled else [])):
                    saved = vars(parse_args())
                self.assertEqual(saved["encoder_normalization"], enabled)
                saved.update(encoder="tu-maxvit_tiny_tf_512.in1k", no_forensic_stem=True, size=4)
                if not enabled:
                    saved.pop("encoder_normalization")  # Existing checkpoints lack this field.
                    saved.pop("decoder_channels")
                model = build_model(encoder=saved["encoder"], encoder_weights=None,
                                    use_forensic_stem=False, encoder_normalization=enabled)
                checkpoint = root / f"checkpoint-{enabled}.pth"
                # Posthoc exports put EMA-derived frozen state in model, ema=None.
                torch.save(dict(args=saved, model=model.state_dict(), ema=None,
                                best=dict(threshold=.5, cls_threshold=0, min_area=0)), checkpoint)
                args = argparse.Namespace(data=str(root), test_csv=str(root / "rows.csv"), checkpoint=checkpoint,
                    path_prefix="", batch_size=1, num_workers=0, out=root / f"output-{enabled}",
                    threshold=None, cls_threshold=None, min_area=None, use_ema=True, zip=False)
                with mock.patch("aic.predict.parse_args", return_value=args), \
                        mock.patch("aic.predict.build_model", wraps=build_model) as builder:
                    predict()
                self.assertEqual(builder.call_args.kwargs["encoder_normalization"], enabled)
                self.assertEqual(builder.call_args.kwargs["decoder_channels"], (256, 128, 64, 32, 16))
                self.assertIsNone(builder.call_args.kwargs["img_size"])
                self.assertIsNone(builder.call_args.kwargs["encoder_weights"])
                with Image.open(args.out / "predictions/fixture_pred.png") as mask:
                    self.assertEqual(mask.size, (5, 3))
                    self.assertEqual(mask.mode, "L")


if __name__ == "__main__":
    unittest.main()
