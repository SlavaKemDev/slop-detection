import copy
import unittest

import torch
from torch.nn import functional as F

from aic.model import ModelEma, build_model, init_experts_from_single


class WarmstartMoeTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.options = dict(encoder="resnet18", encoder_weights=None,
                            decoder_channels=(8, 8, 8, 8, 8))
        self.args = dict(encoder="resnet18", decoder="unet", no_forensic_stem=False,
                         size=64, num_experts=2)

    def parent(self, stem=True):
        single = build_model(**self.options, use_forensic_stem=stem).eval()
        raw = copy.deepcopy(single.state_dict())
        ema = copy.deepcopy(raw)
        ema["net.segmentation_head.0.bias"].add_(0.7)
        single.load_state_dict(ema)
        checkpoint = dict(args={**self.args, "num_experts": 1, "no_forensic_stem": not stem},
                          manifest_sha256="fixed-manifest", model=raw, ema=ema)
        return single, checkpoint

    def check_zero_step(self, device="cpu", dtype=None, stem=True, num_experts=2):
        single, checkpoint = self.parent(stem)
        single = single.to(device)
        target = build_model(**self.options, use_forensic_stem=stem, num_experts=num_experts).to(device).eval()
        router = copy.deepcopy(target.router.state_dict()) if target.router is not None else None
        ema = ModelEma(target)
        args = {**self.args, "no_forensic_stem": not stem, "num_experts": num_experts}
        self.assertEqual(init_experts_from_single(target, checkpoint, args, "fixed-manifest"), "ema")
        ema.module.load_state_dict(target.state_dict())
        if router is not None:
            for key, value in target.router.state_dict().items():
                torch.testing.assert_close(value, router[key], rtol=0, atol=0)
            self.assertNotEqual(next(target.net.decoder.parameters()).data_ptr(),
                                next(target.extra_decoders[0].parameters()).data_ptr())
        images = torch.randn(4, 3, 64, 64, device=device)
        routes = torch.tensor([0, 1, 0, 1] if num_experts == 2 else [0] * 4, device=device)
        with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype or torch.bfloat16,
                                             enabled=dtype is not None):
            expected = single(images)
            for model in (target, ema.module):
                for actual in (model(images), model(images, expert_index=routes)):
                    for left, right in zip(actual, expected):
                        self.assertEqual(left.dtype, right.dtype)
                        tolerance = 0.02 if dtype == torch.bfloat16 else 0.005 if dtype == torch.float16 else 1e-5
                        torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)

    def test_cpu_zero_step_matches_parent_ema_for_any_route_with_and_without_stem(self):
        for stem in (False, True):
            for dtype in (None, torch.bfloat16):
                with self.subTest(stem=stem, dtype=dtype):
                    self.check_zero_step(dtype=dtype, stem=stem)

    def test_single_control_zero_step_uses_the_same_parent_ema(self):
        for stem in (False, True):
            with self.subTest(stem=stem):
                self.check_zero_step(num_experts=1, stem=stem)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA warm-start checks run on the training server")
    def test_cuda_zero_step_autocast_mixed_routes(self):
        dtypes = [torch.float16]
        if torch.cuda.get_device_capability(0)[0] >= 8:
            dtypes.append(torch.bfloat16)
        for stem in (False, True):
            for dtype in dtypes:
                with self.subTest(stem=stem, dtype=dtype):
                    self.check_zero_step(device="cuda", dtype=dtype, stem=stem)

    def test_forced_family_batches_produce_different_gradients_and_independent_updates(self):
        _, checkpoint = self.parent()
        target = build_model(**self.options, use_forensic_stem=True, num_experts=2).train()
        init_experts_from_single(target, checkpoint, self.args, "fixed-manifest")
        images = torch.randn(4, 3, 64, 64)
        images[:2] -= 0.5
        images[2:] += 0.5
        masks = torch.zeros(4, 1, 64, 64)
        masks[:2, :, :8, :8] = 1
        masks[2:] = 1
        optimizer = torch.optim.SGD(target.parameters(), lr=0.01)
        logits, _ = target(images, expert_index=torch.tensor([0, 0, 1, 1]))
        F.binary_cross_entropy_with_logits(logits, masks).backward()
        left = target.net.segmentation_head[0].bias
        right = target.extra_segmentation_heads[0][0].bias
        self.assertGreater(left.grad.item(), 0)
        self.assertLess(right.grad.item(), 0)
        self.assertFalse(torch.equal(left.grad, right.grad))
        optimizer.step()
        self.assertFalse(torch.equal(left, right))

    def test_rejected_parent_does_not_partially_modify_target(self):
        _, checkpoint = self.parent()
        target = build_model(**self.options, use_forensic_stem=True, num_experts=2)
        before = copy.deepcopy(target.state_dict())
        cases = [(checkpoint, {**self.args, "encoder": "resnet34"}, "fixed-manifest"),
                 (checkpoint, {**self.args, "decoder": "fpn"}, "fixed-manifest"),
                 (checkpoint, {**self.args, "no_forensic_stem": True}, "fixed-manifest"),
                 (checkpoint, {**self.args, "size": 32}, "fixed-manifest"),
                 (checkpoint, {**self.args, "decoder_channels": [64, 32, 16, 8, 8]}, "fixed-manifest"),
                 (checkpoint, {**self.args, "encoder_normalization": True}, "fixed-manifest"),
                 (checkpoint, {**self.args, "forensic_fusion": True}, "fixed-manifest"),
                 ({**checkpoint, "args": {**checkpoint["args"], "forensic_fusion": True}}, self.args, "fixed-manifest"),
                 ({**checkpoint, "args": {**checkpoint["args"], "encoder_normalization": True}}, self.args, "fixed-manifest"),
                 (checkpoint, self.args, "different-manifest")]
        for change in ("missing", "shape", "dtype", "meta"):
            altered = {**checkpoint, "ema": dict(checkpoint["ema"])}
            key = "net.segmentation_head.0.bias"
            if change == "missing":
                del altered["ema"][key]
            elif change == "shape":
                altered["ema"][key] = torch.zeros(2)
            elif change == "dtype":
                altered["ema"][key] = altered["ema"][key].double()
            else:
                altered["ema"][key] = torch.empty_like(altered["ema"][key], device="meta")
            cases.append((altered, self.args, "fixed-manifest"))
        for parent, args, manifest in cases:
            with self.assertRaises(ValueError):
                init_experts_from_single(target, parent, args, manifest)
            for key, value in target.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]), key)
        raw_parent = {**checkpoint, "ema": None}
        self.assertEqual(init_experts_from_single(target, raw_parent, self.args, "fixed-manifest"), "model")
        explicit_widths = {**checkpoint, "args": {**checkpoint["args"], "decoder_channels": [256, 128, 64, 32, 16]}}
        self.assertEqual(init_experts_from_single(target, explicit_widths, self.args, "fixed-manifest"), "ema")


if __name__ == "__main__":
    unittest.main()
