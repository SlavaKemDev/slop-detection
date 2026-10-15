import unittest

import cv2
import numpy as np
import torch

from aic.data import IMAGENET_MEAN, IMAGENET_STD
from aic.roi import ROI_POLICY, infer_native_roi, roi_enabled, select_roi_window, validate_roi_policy


class RoiTest(unittest.TestCase):
    def test_policy_exact_keys_types_and_values_or_none(self):
        self.assertEqual(ROI_POLICY, {"type": "coarse_maxmass_replace", "version": 1,
                                      "coarse_size": 448, "fine_size": 640, "window_size": 640})
        self.assertFalse(validate_roi_policy(None))
        self.assertTrue(validate_roi_policy(dict(ROI_POLICY)))
        for bad in (False, {}, "roi", {**ROI_POLICY, "extra": 1},
                    {key: value for key, value in ROI_POLICY.items() if key != "version"}):
            with self.subTest(policy=bad), self.assertRaises(ValueError):
                validate_roi_policy(bad)
        for key, value in (("version", True), ("fine_size", 640.), ("window_size", 448), ("type", "max")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_roi_policy({**ROI_POLICY, key: value})

    def test_maxmass_portrait_landscape_small_and_constant_ties(self):
        for shape, expected in (((800, 500), (120, 0, 640, 500)),
                                ((500, 800), (0, 140, 500, 640)),
                                ((740, 790), (70, 90, 640, 640))):
            probability = np.zeros(shape, np.float32)
            top, left, h, w = expected
            probability[top:top+h, left:left+w] = 1
            self.assertEqual(select_roi_window(probability), expected)
        self.assertEqual(select_roi_window(np.ones((93, 71), np.float32)), (0, 0, 93, 71))
        self.assertEqual(select_roi_window(np.zeros((800, 900), np.float32)), (0, 0, 640, 640))
        self.assertEqual(select_roi_window(np.full((800, 900), .1, np.float32)), (0, 0, 640, 640))

    def test_roi_enabled_requires_exact_supported_architecture_only_when_enabled(self):
        self.assertFalse(roi_enabled({}))
        self.assertFalse(roi_enabled(dict(encoder="unknown", roi_policy=None)))
        saved = dict(encoder="timm-efficientnet-b4", decoder="unet", size=768,
                     no_forensic_stem=False, roi_policy=dict(ROI_POLICY))
        self.assertTrue(roi_enabled(saved))
        self.assertTrue(roi_enabled({**saved, "decoder_channels": [256, 128, 64, 32, 16]}))
        for key, value in (("encoder", "tu-maxvit_tiny_tf_512.in1k"), ("decoder", "fpn"),
                           ("size", 640), ("no_forensic_stem", True), ("num_experts", 2),
                           ("num_experts", True), ("encoder_normalization", True),
                           ("forensic_fusion", True), ("decoder_channels", [64, 32, 16, 8, 8]),
                           ("decoder_channels", None)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Unsupported ROI"):
                roi_enabled({**saved, key: value})

    def test_integral_matches_brute_force_all_valid_windows(self):
        probability = np.random.default_rng(42).random((642, 643), dtype=np.float32)
        sums = np.array([[probability[top:top+640, left:left+640].sum(dtype=np.float64)
                          for left in range(4)] for top in range(3)])
        top, left = np.unravel_index(sums.argmax(), sums.shape)
        self.assertEqual(select_roi_window(probability), (top, left, 640, 640))
        for bad in (np.empty((0, 3), np.float32), np.ones((2, 3, 1), np.float32),
                    np.ones((2, 3), np.uint8), np.array([[np.nan]], np.float32), np.array([[np.inf]])):
            with self.subTest(probability=bad), self.assertRaises(ValueError):
                select_roi_window(bad)

    def test_exact_two_forwards_normalization_native_replacement_and_coarse_class(self):
        class Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inputs = []
                self.coarse = torch.full((1, 1, 448, 448), .2)
                self.coarse[:, :, 80:400, 100:420] = .8

            def forward(self, tensor):
                self.inputs.append(tensor.detach().clone())
                if len(self.inputs) == 1:
                    return torch.logit(self.coarse), torch.tensor([[-1.]])
                if len(self.inputs) == 2:
                    return torch.full((1, 1, 640, 640), 1.), torch.tensor([[8.]])
                raise AssertionError("A third model call is forbidden")

        rgb = np.random.default_rng(42).integers(0, 256, (720, 800, 3), dtype=np.uint8)
        for channels_last in (False, True):
            model = Stub()
            result, cls = infer_native_roi(model, rgb, "cpu", torch.float16, channels_last)
            self.assertFalse(model.training)
            self.assertEqual(len(model.inputs), 2)
            self.assertEqual(tuple(model.inputs[0].shape), (1, 3, 448, 448))
            self.assertEqual(tuple(model.inputs[1].shape), (1, 3, 640, 640))
            coarse = cv2.resize(torch.sigmoid(torch.logit(model.coarse))[0, 0].numpy(),
                                (800, 720), interpolation=cv2.INTER_LINEAR)
            top, left, h, w = select_roi_window(coarse)
            for image, size, actual in ((rgb, 448, model.inputs[0]),
                    (rgb[top:top+h, left:left+w], 640, model.inputs[1])):
                resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
                expected = (resized.astype(np.float32) / 255. - IMAGENET_MEAN) / IMAGENET_STD
                np.testing.assert_array_equal(actual[0].numpy(), expected.transpose(2, 0, 1))
                self.assertEqual(actual.is_contiguous(memory_format=torch.channels_last), channels_last)
            outside = np.ones(result.shape, bool)
            outside[top:top+h, left:left+w] = False
            np.testing.assert_array_equal(result[outside], coarse[outside])
            np.testing.assert_allclose(result[~outside], torch.sigmoid(torch.tensor(1.)).item(), rtol=1e-6)
            self.assertEqual(result.dtype, np.float32)
            self.assertEqual(result.shape, rgb.shape[:2])
            self.assertEqual(cls, torch.sigmoid(torch.tensor(-1.)).item())

    def test_small_native_image_is_entire_fine_result_and_bad_rgb_is_rejected(self):
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, tensor):
                self.calls += 1
                return torch.ones((1, 1, *tensor.shape[-2:])) * self.calls, torch.tensor([[self.calls * 1.]])

        model = Constant()
        result, cls = infer_native_roi(model, np.zeros((17, 23, 3), np.uint8), "cpu", torch.float16, False)
        self.assertEqual(model.calls, 2)
        self.assertEqual(result.shape, (17, 23))
        np.testing.assert_allclose(result, torch.sigmoid(torch.tensor(2.)).item(), rtol=1e-6)
        self.assertEqual(cls, torch.sigmoid(torch.tensor(1.)).item())
        for bad in (np.zeros((0, 3, 3), np.uint8), np.zeros((2, 3), np.uint8),
                    np.zeros((2, 3, 4), np.uint8), np.zeros((2, 3, 3), np.float32)):
            with self.subTest(rgb=bad), self.assertRaises(ValueError):
                infer_native_roi(model, bad, "cpu", torch.float16, False)
        self.assertEqual(model.calls, 2)

    def test_nonfinite_mask_or_class_in_either_forward_aborts(self):
        class Nonfinite(torch.nn.Module):
            def __init__(self, bad_call, output, value):
                super().__init__()
                self.bad_call, self.output, self.value, self.calls = bad_call, output, value, 0

            def forward(self, tensor):
                self.calls += 1
                mask, cls = torch.zeros((1, 1, *tensor.shape[-2:])), torch.zeros((1, 1))
                if self.calls == self.bad_call:
                    if self.output == "mask":
                        mask[0, 0, 0, 0] = self.value
                    else:
                        cls[0, 0] = self.value
                return mask, cls

        for bad_call in (1, 2):
            for output in ("mask", "cls"):
                for value in (float("nan"), float("inf"), -float("inf")):
                    model = Nonfinite(bad_call, output, value)
                    with self.subTest(call=bad_call, output=output, value=value), \
                            self.assertRaisesRegex(ValueError, "Non-finite ROI"):
                        infer_native_roi(model, np.zeros((17, 23, 3), np.uint8), "cpu", torch.float16, False)
                    self.assertEqual(model.calls, bad_call)


if __name__ == "__main__":
    unittest.main()
