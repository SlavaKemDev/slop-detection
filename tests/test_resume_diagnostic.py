import copy
import unittest

import torch
from timm.layers import BatchNormAct2d

from aic.losses import SegmentationLoss
from scripts.diagnose_training_resume import diagnose_case, fp32_batchnorm_hooks, gradient_diagnostics


class InvalidGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        return gradient * float("nan")


class TinyModel(torch.nn.Module):
    def __init__(self, failure=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.5))
        self.failure = failure

    def forward(self, images):
        value = self.weight
        if self.failure == "forward":
            value = value * float("nan")
        if self.failure == "backward":
            value = InvalidGradient.apply(value)
        return value.expand(len(images), 1, 2, 2), value.expand(len(images), 1)


class ResumeDiagnosticTest(unittest.TestCase):
    def test_fp32_bn_is_bounded_to_diagnostic_and_restores_dtype(self):
        for cls in (torch.nn.BatchNorm2d, BatchNormAct2d):
            with self.subTest(cls=cls):
                module = cls(3).train()
                reference = copy.deepcopy(module)
                image = torch.randn(2, 3, 4, 4).to(torch.bfloat16).requires_grad_()
                expected = reference(image.float()).to(image.dtype)
                handles = fp32_batchnorm_hooks(module)
                try:
                    actual = module(image)
                    self.assertEqual(actual.dtype, image.dtype)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    actual.float().sum().backward()
                    self.assertTrue(torch.isfinite(image.grad).all())
                    torch.testing.assert_close(module.running_var, reference.running_var, rtol=0, atol=0)
                finally:
                    for handle in handles:
                        handle.remove()
                self.assertFalse(module._forward_pre_hooks)
                self.assertFalse(module._forward_hooks)

    def test_gradient_summary_accumulates_large_finite_values_in_fp64(self):
        module = torch.nn.Linear(2, 1, bias=False)
        module.weight.grad = torch.full_like(module.weight, 1e20)
        summary = gradient_diagnostics(module)
        self.assertAlmostEqual(summary["finite_gradients_norm_fp64"] / (2 ** .5 * 1e20), 1., places=6)
        self.assertEqual(summary["largest_finite_gradients"][0]["name"], "weight")

    def test_reports_first_failure_stage_and_fresh_moments_isolate_corrupt_adam(self):
        batch = {"image": torch.ones(2, 3, 2, 2), "mask": torch.zeros(2, 1, 2, 2),
                 "label": torch.zeros(2), "index": torch.tensor([7, 9])}
        for failure in ("forward", "backward", "optimizer", None):
            with self.subTest(failure=failure):
                model = TinyModel(failure)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
                model.weight.grad = torch.ones_like(model.weight)
                optimizer.step()
                optimizer.state[model.weight]["exp_avg_sq"].fill_(-1.)
                if failure != "optimizer":
                    optimizer.state.clear()
                initial = copy.deepcopy(model.state_dict())
                result = diagnose_case(model, optimizer, [batch] * 4, SegmentationLoss(), "cpu")
                self.assertEqual(result["batches"][0]["train_indices"], [7, 9])
                self.assertEqual(result["successful_steps"], 4 if failure is None else 0)
                if failure:
                    self.assertEqual(result["batches"][-1]["failure_stage"], failure)
                    self.assertTrue(result["batches"][-1]["nonfinite"])
                if failure in ("forward", "backward"):
                    torch.testing.assert_close(model.weight, initial["weight"], rtol=0, atol=0)
                if failure == "optimizer":
                    self.assertEqual(result["initial"]["adam_sq"]["weight"]["negative"], 1)
                    self.assertEqual(result["initial"]["adam_sq"]["weight"]["min"], -1.)


if __name__ == "__main__":
    unittest.main()
