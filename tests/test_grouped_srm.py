import pytest
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from aic.model import ForensicFeatures


def test_grouped_srm_preserves_dense_outputs_and_input_gradient():
    module = ForensicFeatures().double().eval()
    image = torch.randn(2, 3, 17, 19, dtype=torch.float64, requires_grad=True)
    expected = F.conv2d(image, module.srm, padding=2)
    actual = module.srm_residuals(image)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    weights = torch.randn_like(expected)
    dense_grad = torch.autograd.grad((expected * weights).sum(), image, retain_graph=True)[0]
    actual_grad = torch.autograd.grad((actual * weights).sum(), image)[0]
    torch.testing.assert_close(actual_grad, dense_grad, atol=1e-12, rtol=1e-12)
    assert list(module.state_dict()) == ["srm", "bayar.weight", "project.0.weight",
                                        "project.1.weight", "project.1.bias",
                                        "project.1.running_mean", "project.1.running_var",
                                        "project.1.num_batches_tracked"]


def test_grouped_srm_counts_only_nonzero_rgb_channel_connections():
    module = ForensicFeatures().eval()
    image = torch.rand(1, 3, 64, 64)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        module.srm_residuals(image)
    assert counter.get_total_flops() == 1_843_200


@pytest.mark.parametrize("activation", ["abs", "logabs", "square", "tlu"])
def test_complete_forensic_features_match_original_dense_recipe(activation):
    module = ForensicFeatures(activation).double().eval()
    image = torch.rand(2, 3, 32, 32, dtype=torch.float64)
    residual = torch.cat([F.conv2d(image, module.srm, padding=2), module.bayar(image)], dim=1)
    if activation == "tlu":
        expected = module.project(residual.clamp(-3, 3))
    else:
        value = {"abs": torch.abs, "logabs": lambda x: torch.log1p(x.abs()),
                 "square": torch.square}[activation](residual)
        expected = module.project(F.avg_pool2d(value, 4, 4))
    torch.testing.assert_close(module(image), expected, rtol=1e-12, atol=1e-12)
