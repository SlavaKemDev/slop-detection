import copy
import unittest
from unittest import mock

import torch
from torch.utils.data import DataLoader

from aic.engine import clip_gradients, train_one_epoch
from aic.model import ModelEma


class FiniteValueInvalidGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.new_tensor(1.)

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float("nan"))


class FiniteValueInfiniteGradient(FiniteValueInvalidGradient):
    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float("inf"))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.5))

    def forward(self, images):
        return self.weight.expand(len(images), 1, 2, 2), self.weight.expand(len(images), 1)


class TrainingFiniteTest(unittest.TestCase):
    def fixtures(self):
        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        model.weight.grad = torch.ones_like(model.weight)
        optimizer.step()  # Populate state, as in an actual resumed optimizer.
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        ema = ModelEma(model)
        data = [dict(image=torch.ones(3, 2, 2), mask=torch.zeros(1, 2, 2), label=torch.tensor(0.))]
        return model, optimizer, scheduler, ema, DataLoader(data)

    def test_invalid_loss_or_gradient_preserves_weights_optimizer_scheduler_and_ema(self):
        for failure in ("loss", "nan_gradient", "inf_gradient"):
            with self.subTest(failure=failure):
                model, optimizer, scheduler, ema, loader = self.fixtures()
                before_weight = model.weight.detach().clone()
                before_optimizer = copy.deepcopy(optimizer.state_dict())
                before_scheduler = scheduler.state_dict().copy()
                before_ema = ema.module.weight.detach().clone()
                backward = mock.Mock(return_value=None)
                model.weight.register_hook(backward)

                def criterion(mask, cls, target, label):
                    if failure == "loss":
                        value = mask.sum() * float("nan")
                    else:
                        invalid = FiniteValueInvalidGradient if failure == "nan_gradient" else FiniteValueInfiniteGradient
                        value = invalid.apply(mask.sum())
                    return value, {"total": value.detach().item()}

                expected = FloatingPointError if failure == "loss" else RuntimeError
                message = "Non-finite training loss at batch 1" if failure == "loss" else "non-finite"
                with mock.patch.object(optimizer, "step", wraps=optimizer.step) as step, \
                        mock.patch.object(scheduler, "step", wraps=scheduler.step) as schedule, \
                        mock.patch.object(ema, "update", wraps=ema.update) as update, \
                        self.assertRaisesRegex(expected, message):
                    train_one_epoch(model, loader, criterion, optimizer, scheduler, "cpu",
                                    torch.amp.GradScaler("cpu", enabled=False), ema, amp_dtype=torch.bfloat16)
                step.assert_not_called()
                schedule.assert_not_called()
                update.assert_not_called()
                self.assertEqual(backward.call_count, 0 if failure == "loss" else 1)
                torch.testing.assert_close(model.weight, before_weight, rtol=0, atol=0)
                torch.testing.assert_close(ema.module.weight, before_ema, rtol=0, atol=0)
                self.assertEqual(scheduler.state_dict(), before_scheduler)
                after_optimizer = optimizer.state_dict()
                self.assertEqual(after_optimizer["param_groups"], before_optimizer["param_groups"])
                for key, value in before_optimizer["state"][0].items():
                    torch.testing.assert_close(after_optimizer["state"][0][key], value, rtol=0, atol=0)

    def test_normal_clipping_is_bitwise_equal_to_torch(self):
        for dtype in (torch.float32, torch.float64):
            for max_norm in (.5, 100.):
                with self.subTest(dtype=dtype, max_norm=max_norm):
                    params = [torch.nn.Parameter(torch.zeros(2, 3, dtype=dtype)),
                              torch.nn.Parameter(torch.zeros(4, dtype=dtype)),
                              torch.nn.Parameter(torch.zeros(1, dtype=dtype))]
                    for i, param in enumerate(params[:-1]):
                        param.grad = torch.arange(1., param.numel() + 1, dtype=dtype).view_as(param) * (i + 1)
                    reference = [torch.nn.Parameter(param.detach().clone()) for param in params]
                    for source, target in zip(params, reference):
                        target.grad = source.grad.clone() if source.grad is not None else None
                    expected_norm = torch.nn.utils.clip_grad_norm_(reference, max_norm, error_if_nonfinite=True)
                    norm = clip_gradients(iter(params), max_norm)
                    self.assertTrue(torch.equal(norm, expected_norm))
                    for actual, expected in zip(params, reference):
                        if expected.grad is None:
                            self.assertIsNone(actual.grad)
                        else:
                            self.assertTrue(torch.equal(actual.grad, expected.grad))

    def test_finite_overflowing_gradients_are_nonzero_and_clipped_using_fp64_norm(self):
        params = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(3))]
        params[0].grad = torch.tensor([3e20, -4e20])
        params[1].grad = torch.tensor([1e20, -2e20, 5e20])
        before = [param.grad.clone() for param in params]
        expected_norm = torch.linalg.vector_norm(torch.cat([grad.double() for grad in before]))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            torch.nn.utils.clip_grad_norm_(params, .75, error_if_nonfinite=True)
        norm = clip_gradients(params, .75)
        self.assertEqual(norm.dtype, torch.float64)
        torch.testing.assert_close(norm, expected_norm, rtol=1e-15, atol=0)
        after = torch.cat([param.grad.double() for param in params])
        self.assertTrue(torch.isfinite(after).all())
        self.assertEqual(torch.count_nonzero(after).item(), after.numel())
        self.assertLessEqual(torch.linalg.vector_norm(after).item(), .75 * (1 + 1e-6))
        self.assertGreater(torch.linalg.vector_norm(after).item(), .74999)
        for param, original in zip(params, before):
            torch.testing.assert_close(param.grad.double(), original.double() * (.75 / (expected_norm + 1e-6)),
                                       rtol=1e-6, atol=0)

    def test_nonfinite_gradient_or_unrelated_error_never_mutates_gradients(self):
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(invalid=invalid):
                param = torch.nn.Parameter(torch.zeros(2))
                param.grad = torch.tensor([1., invalid])
                before = param.grad.clone()
                with self.assertRaisesRegex(RuntimeError, "non-finite"):
                    clip_gradients([param], 1.)
                torch.testing.assert_close(param.grad, before, rtol=0, atol=0, equal_nan=True)
        param = torch.nn.Parameter(torch.zeros(2))
        param.grad = torch.ones_like(param)
        with mock.patch("torch.nn.utils.clip_grad_norm_", side_effect=RuntimeError("unrelated failure")), \
                self.assertRaisesRegex(RuntimeError, "unrelated failure"):
            clip_gradients([param], 1.)
        self.assertTrue(torch.equal(param.grad, torch.ones_like(param)))

    def test_enabled_scaler_keeps_normal_overflow_skip_and_scale_backoff(self):
        model, optimizer, _, _, loader = self.fixtures()
        before_weight = model.weight.detach().clone()
        scaler = torch.amp.GradScaler("cpu", init_scale=128., enabled=True)

        def criterion(mask, cls, target, label):
            return FiniteValueInvalidGradient.apply(mask.sum()), {"total": 1.}

        with mock.patch.object(optimizer, "step", wraps=optimizer.step) as step, \
                mock.patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
            train_one_epoch(model, loader, criterion, optimizer, None, "cpu", scaler)
        step.assert_not_called()
        self.assertFalse(clip.call_args.kwargs["error_if_nonfinite"])
        self.assertEqual(scaler.get_scale(), 64.)
        torch.testing.assert_close(model.weight, before_weight, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
