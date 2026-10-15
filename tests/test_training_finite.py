import copy
import unittest
from unittest import mock

import torch
from torch.utils.data import DataLoader

from aic.engine import train_one_epoch
from aic.model import ModelEma


class FiniteValueInvalidGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.new_tensor(1.)

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float("nan"))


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
        for bad_loss in (True, False):
            with self.subTest(bad_loss=bad_loss):
                model, optimizer, scheduler, ema, loader = self.fixtures()
                before_weight = model.weight.detach().clone()
                before_optimizer = copy.deepcopy(optimizer.state_dict())
                before_scheduler = scheduler.state_dict().copy()
                before_ema = ema.module.weight.detach().clone()
                backward = mock.Mock(return_value=None)
                model.weight.register_hook(backward)

                def criterion(mask, cls, target, label):
                    value = mask.sum() * float("nan") if bad_loss else FiniteValueInvalidGradient.apply(mask.sum())
                    return value, {"total": value.detach().item()}

                expected = FloatingPointError if bad_loss else RuntimeError
                message = "Non-finite training loss at batch 1" if bad_loss else "non-finite"
                with mock.patch.object(optimizer, "step", wraps=optimizer.step) as step, \
                        mock.patch.object(scheduler, "step", wraps=scheduler.step) as schedule, \
                        mock.patch.object(ema, "update", wraps=ema.update) as update, \
                        self.assertRaisesRegex(expected, message):
                    train_one_epoch(model, loader, criterion, optimizer, scheduler, "cpu",
                                    torch.amp.GradScaler("cpu", enabled=False), ema, amp_dtype=torch.bfloat16)
                step.assert_not_called()
                schedule.assert_not_called()
                update.assert_not_called()
                self.assertEqual(backward.call_count, 0 if bad_loss else 1)
                torch.testing.assert_close(model.weight, before_weight, rtol=0, atol=0)
                torch.testing.assert_close(ema.module.weight, before_ema, rtol=0, atol=0)
                self.assertEqual(scheduler.state_dict(), before_scheduler)
                after_optimizer = optimizer.state_dict()
                self.assertEqual(after_optimizer["param_groups"], before_optimizer["param_groups"])
                for key, value in before_optimizer["state"][0].items():
                    torch.testing.assert_close(after_optimizer["state"][0][key], value, rtol=0, atol=0)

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
