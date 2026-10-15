import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from aic.losses import SegmentationLoss, SoftDiceLoss
from aic.train import parse_args


class PositiveDiceTest(unittest.TestCase):
    def fixtures(self, dtype=torch.float32):
        logits = torch.linspace(-2., 2., 24, dtype=dtype).view(4, 1, 2, 3).requires_grad_()
        target = torch.zeros_like(logits)
        target[0, 0, 0, 0] = 1
        target[2, 0, 1, 1:] = 1
        return logits, target

    def test_default_path_and_gradients_are_bitwise_legacy(self):
        for dtype in (torch.float32, torch.float64):
            for explicit_false in (False, True):
                with self.subTest(dtype=dtype, explicit_false=explicit_false):
                    logits, target = self.fixtures(dtype)
                    probs = torch.sigmoid(logits)
                    inter = (probs * target).sum((1, 2, 3))
                    denom = probs.sum((1, 2, 3)) + target.sum((1, 2, 3))
                    expected = 1. - ((2 * inter + 1.) / (denom + 1.)).mean()
                    loss = (SoftDiceLoss(pos_only=False) if explicit_false else SoftDiceLoss())(logits, target)
                    self.assertTrue(torch.equal(loss, expected))
                    actual_grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
                    expected_grad = torch.autograd.grad(expected, logits)[0]
                    self.assertTrue(torch.equal(actual_grad, expected_grad))

    def test_mixed_batch_averages_nonempty_gt_and_negative_dice_gradients_are_zero(self):
        logits, target = self.fixtures(torch.float64)
        positive = target.sum((1, 2, 3)) > 0
        smooth = .3
        probs = torch.sigmoid(logits[positive])
        row_dice = (2 * (probs * target[positive]).sum((1, 2, 3)) + smooth) / (
            probs.sum((1, 2, 3)) + target[positive].sum((1, 2, 3)) + smooth)
        loss = SoftDiceLoss(smooth=smooth, pos_only=True)(logits, target)
        torch.testing.assert_close(loss, 1. - row_dice.mean(), rtol=0, atol=0)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[~positive], torch.zeros_like(logits.grad[~positive])))
        self.assertGreater(torch.count_nonzero(logits.grad[positive]).item(), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_all_negative_dice_is_finite_graph_zero_with_zero_backward(self):
        logits = torch.linspace(-10., 10., 12).view(2, 1, 2, 3).requires_grad_()
        loss = SoftDiceLoss(pos_only=True)(logits, torch.zeros_like(logits))
        self.assertTrue(loss.requires_grad)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_combined_loss_keeps_bce_and_classification_gradients_on_negatives(self):
        logits, target = self.fixtures(torch.float64)
        cls = torch.tensor([[-.4], [.2], [.6], [-.8]], dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([1., 0., 1., 0.], dtype=torch.float64)
        criterion = SegmentationLoss(positive_only_dice=True)
        loss, parts = criterion(logits, cls, target, labels)
        pixel = F.binary_cross_entropy_with_logits(logits, target)
        image_loss = F.binary_cross_entropy_with_logits(cls.flatten(), labels)
        expected = pixel + SoftDiceLoss(pos_only=True)(logits, target) + .5 * image_loss
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        pixel_grad = torch.autograd.grad(pixel, logits, retain_graph=True)[0]
        cls_grad = torch.autograd.grad(.5 * image_loss, cls, retain_graph=True)[0]
        loss.backward()
        negative = target.sum((1, 2, 3)) == 0
        torch.testing.assert_close(logits.grad[negative], pixel_grad[negative], rtol=0, atol=0)
        torch.testing.assert_close(cls.grad, cls_grad, rtol=0, atol=0)
        self.assertTrue((logits.grad[negative] != 0).all())
        self.assertTrue((cls.grad[negative] != 0).all())
        self.assertEqual(parts["pixel"], pixel.item())
        self.assertEqual(parts["cls"], image_loss.item())

    def test_training_flag_defaults_off_and_is_saved_in_parsed_args(self):
        for enabled in (False, True):
            with mock.patch("sys.argv", ["train", "--data", "unused", "--index", "unused"]
                            + (["--positive-only-dice"] if enabled else [])):
                args = vars(parse_args())
            self.assertIs(args["positive_only_dice"], enabled)


if __name__ == "__main__":
    unittest.main()
