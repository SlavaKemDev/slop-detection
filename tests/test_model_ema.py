import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn

from aic.model import ModelEma


class ModelEmaTests(unittest.TestCase):
    def check_updates(self, device="cpu", dtype=torch.float32, tied=False, source_dtype=None):
        torch.manual_seed(42)
        model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
        model.register_buffer("srm", torch.randn(3, 3, 5, 5))
        if tied:
            model.register_parameter("tied_weight", model[0].weight)
        model = model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
        ema = ModelEma(model, decay=0.99)
        legacy = copy.deepcopy(model).eval()
        if source_dtype is not None:
            model = model.to(dtype=source_dtype)
        with torch.no_grad(), patch("torch._foreach_mul_", wraps=torch._foreach_mul_) as multiply, patch(
            "torch._foreach_add_", wraps=torch._foreach_add_
        ) as add, patch("torch._foreach_copy_", wraps=torch._foreach_copy_) as copy_buffers:
            for step in range(50):
                for value in model.state_dict().values():
                    if value.dtype.is_floating_point:
                        value.copy_(torch.randn_like(value) * (step + 1) / 7)
                    else:
                        value.add_(step + 1)
                current = model.state_dict()
                for key, value in legacy.state_dict().items():
                    if value.dtype.is_floating_point:
                        value.mul_(0.99).add_(current[key].detach(), alpha=1.0 - 0.99)
                    else:
                        value.copy_(current[key])
                ema.update(model)
                for key, value in ema.module.state_dict().items():
                    self.assertTrue(torch.equal(value, legacy.state_dict()[key]), f"step={step} state={key}")
                    self.assertEqual(value.dtype, legacy.state_dict()[key].dtype)
            fast = dtype == torch.float32 and source_dtype is None and not tied
            self.assertEqual(multiply.call_count, 50 if fast else 0)
            self.assertEqual(add.call_count, 50 if fast else 0)
            self.assertEqual(copy_buffers.call_count, 50 if fast else 0)

    def test_cpu_fp32_matches_legacy_including_all_buffers(self):
        self.check_updates()

    def test_legacy_fallback_keeps_rounding_aliases_and_dtype_conversion(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            with self.subTest(dtype=dtype):
                self.check_updates(dtype=dtype)
        with self.subTest(tied=True):
            self.check_updates(tied=True)
        with self.subTest(source_dtype=torch.float16):
            self.check_updates(source_dtype=torch.float16)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is checked on the training server")
    def test_cuda_fp32_matches_legacy_including_all_buffers(self):
        self.check_updates(device="cuda")


if __name__ == "__main__":
    unittest.main()
