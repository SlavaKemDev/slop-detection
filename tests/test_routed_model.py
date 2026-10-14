import unittest

import torch

from aic.model import build_model


class RoutedModelTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.kwargs = dict(encoder="resnet18", encoder_weights=None,
                           use_forensic_stem=False, decoder_channels=(16, 8, 4, 4, 4))

    def test_single_expert_keeps_original_state_and_forward(self):
        model = build_model(**self.kwargs).eval()
        self.assertEqual(set(model.state_dict()), {"net." + key for key in model.net.state_dict()})
        image = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            actual = model(image)
            expected = model.net(image)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right)

    def test_eval_only_runs_selected_decoder_and_encoder_once(self):
        model = build_model(**self.kwargs, num_experts=2).eval()
        with torch.no_grad():
            model.router.weight.zero_()
            model.router.bias.copy_(torch.tensor([-1.0, 1.0]))
        calls = [0, 0, 0]
        def record(index):
            def hook(*args):
                calls[index] += 1
            return hook
        handles = [module.register_forward_hook(record(i)) for i, module in enumerate(
            [model.net.encoder, model.net.decoder, model.extra_decoders[0]])]
        with torch.no_grad():
            masks, labels, router = model(torch.randn(1, 3, 64, 64), return_router=True)
        for handle in handles:
            handle.remove()
        self.assertEqual(calls, [1, 0, 1])
        self.assertEqual(masks.shape, (1, 1, 64, 64))
        self.assertEqual(labels.shape, (1, 1))
        self.assertEqual(router.argmax(1).tolist(), [1])

    def test_mixed_forced_routes_train_both_decoders_and_router(self):
        model = build_model(**self.kwargs, num_experts=2).train()
        image = torch.randn(4, 3, 64, 64)
        routes = torch.tensor([0, 1, 0, 1])
        masks, labels, router = model(image, expert_index=routes, return_router=True)
        loss = masks.square().mean() + labels.square().mean()
        loss = loss + torch.nn.functional.cross_entropy(router, routes)
        loss.backward()
        for module in (model.net.encoder, model.net.decoder,
                       model.extra_decoders[0], model.router):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for p in module.parameters()))
        with self.assertRaisesRegex(ValueError, "expert_index"):
            model(image, expert_index=torch.tensor([0, 2, 0, 1]))

    def check_autocast_routes(self, device):
        for stem in (False, True):
            with self.subTest(device=device, forensic_stem=stem):
                kwargs = {**self.kwargs, "use_forensic_stem": stem}
                model = build_model(**kwargs, num_experts=2).to(device).train()
                image = torch.randn(4, 3, 64, 64, device=device)
                routes = torch.tensor([0, 1, 0, 1], device=device)
                with torch.autocast(device, dtype=torch.bfloat16):
                    masks, labels, router = model(image, expert_index=routes, return_router=True)
                    loss = (masks.float().square().mean() + labels.float().square().mean()
                            + torch.nn.functional.cross_entropy(router.float(), routes))
                loss.backward()
                self.assertEqual(masks.dtype, torch.bfloat16)
                for decoder in (model.net.decoder, model.extra_decoders[0]):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                        for p in decoder.parameters()))
                model.eval()
                with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
                    self.assertEqual(model(image)[0].dtype, torch.bfloat16)

    def test_cpu_autocast_mixed_routes(self):
        self.check_autocast_routes("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_autocast_mixed_routes(self):
        self.check_autocast_routes("cuda")


if __name__ == "__main__":
    unittest.main()
