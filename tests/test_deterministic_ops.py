import pytest
import torch
import torch.nn.functional as F

from aic.deterministic_ops import interpolate_bilinear


@pytest.mark.parametrize("source,target", [((2, 2), (7, 9)), ((4, 7), (3, 5)),
                                          ((1, 3), (5, 1)), ((8, 6), (16, 11))])
def test_bilinear_forward_and_gradient_match_native(source, target):
    image = torch.randn(1, 2, *source, dtype=torch.float64, requires_grad=True)
    expected = F.interpolate(image, size=target, mode="bilinear", align_corners=False)
    actual = interpolate_bilinear(image, target)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.randn_like(actual)
    expected_gradient = torch.autograd.grad(expected, image, gradient)[0]
    actual_gradient = torch.autograd.grad(actual, image, gradient)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-12, atol=1e-12)


def test_bilinear_passes_double_gradcheck():
    image = torch.randn(1, 1, 2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda value: interpolate_bilinear(value, (7, 9)), (image,))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mixed_precision_gradient_keeps_input_dtype(dtype):
    image = torch.randn(1, 2, 3, 4, dtype=dtype, requires_grad=True)
    result = interpolate_bilinear(image, (7, 9))
    expected = F.interpolate(image, size=(7, 9), mode="bilinear", align_corners=False)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    result.float().square().mean().backward()
    assert image.grad.dtype == dtype and torch.isfinite(image.grad).all()
    reference = image.detach().float().requires_grad_()
    F.interpolate(reference, size=(7, 9), mode="bilinear", align_corners=False).square().mean().backward()
    torch.testing.assert_close(image.grad.float(), reference.grad, rtol=0.02, atol=0.002)


def test_actual_forensic_scale_has_correct_repeatable_gradient():
    image = torch.randn(1, 2, 96, 96, requires_grad=True)
    gradient = torch.randn(1, 2, 384, 384)
    expected = F.interpolate(image, size=(384, 384), mode="bilinear", align_corners=False)
    reference = torch.autograd.grad(expected, image, gradient)[0]
    first = torch.autograd.grad(interpolate_bilinear(image, (384, 384)), image, gradient)[0]
    second = torch.autograd.grad(interpolate_bilinear(image, (384, 384)), image, gradient)[0]
    torch.testing.assert_close(first, reference, rtol=2e-5, atol=1e-5)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("size", [(0, 3), (3, -1), (1, 2, 3)])
def test_invalid_output_size_fails(size):
    with pytest.raises(ValueError):
        interpolate_bilinear(torch.zeros(1, 1, 2, 2), size)
