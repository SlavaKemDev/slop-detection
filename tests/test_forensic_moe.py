import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

from aic.data import IMAGENET_MEAN, IMAGENET_STD
from aic.model import ForensicFeatures, build_model, init_experts_from_single
from scripts.evaluate_final_experts import convert_expert_state, export_checkpoint
from tests.test_forensic_fusion import TinyUnet


class ForensicMoeTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.constructor = mock.patch('aic.model.smp.Unet', side_effect=TinyUnet)
        self.constructor.start()
        self.addCleanup(self.constructor.stop)
        self.download = mock.patch('aic.model.smp.encoders.hf_hub_download', side_effect=AssertionError('No downloads'))
        self.download.start()
        self.addCleanup(self.download.stop)
        self.options = dict(encoder='tu-maxvit_tiny_tf_512.in1k', encoder_weights=None,
            encoder_normalization=True, forensic_fusion=True, decoder_channels=(64, 32, 16, 8, 8), img_size=16)
        self.args = dict(encoder=self.options['encoder'], decoder='unet', size=16, no_forensic_stem=False,
            decoder_channels=[64, 32, 16, 8, 8], encoder_normalization=True, forensic_fusion=True, num_experts=2)
        self.raw = torch.rand(4, 3, 16, 16)
        self.image = ((self.raw - torch.as_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) /
                      torch.as_tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def parent_and_moe(self):
        parent = build_model(**self.options).eval()
        raw_state = copy.deepcopy(parent.state_dict())
        with torch.no_grad():
            parent.forensic_mix.weight.normal_(std=.02)
            parent.forensic_mix.bias.fill_(.1)
            parent.net.segmentation_head.bias.add_(.7)
        checkpoint = dict(args={**self.args, 'num_experts': 1}, manifest_sha256='fixed', epoch=16,
                          model=raw_state, ema=copy.deepcopy(parent.state_dict()))
        target = build_model(**self.options, num_experts=2).eval()
        router = copy.deepcopy(target.router.state_dict())
        self.assertEqual(init_experts_from_single(target, checkpoint, self.args, 'fixed'), 'ema')
        for key, value in router.items():
            self.assertTrue(torch.equal(value, target.router.state_dict()[key]))
        return parent, target, checkpoint

    def test_ema_clone_matches_parent_for_both_heads_mixed_and_rgb_routes_without_storage_aliases(self):
        parent, target, checkpoint = self.parent_and_moe()
        state = target.state_dict()
        for original, extra in [('net.decoder.', 'extra_decoders.0.'),
                                ('net.segmentation_head.', 'extra_segmentation_heads.0.')]:
            for key in state:
                if key.startswith(original):
                    other = extra + key[len(original):]
                    self.assertTrue(torch.equal(state[key], state[other]))
                    self.assertNotEqual(state[key].untyped_storage().data_ptr(), state[other].untyped_storage().data_ptr())
        self.assertEqual(sum(isinstance(module, ForensicFeatures) for module in target.modules()), 1)
        for key in checkpoint['ema']:
            self.assertNotEqual(state[key].untyped_storage().data_ptr(), checkpoint['ema'][key].untyped_storage().data_ptr())
            if key.startswith(('forensic.', 'forensic_mix.')):
                self.assertTrue(torch.equal(state[key], checkpoint['ema'][key]))
        for dtype in (None, torch.bfloat16):
            with torch.no_grad(), torch.autocast('cpu', dtype=dtype or torch.bfloat16, enabled=dtype is not None):
                expected = parent(self.image)
                for routes in (None, torch.zeros(4, dtype=torch.long), torch.ones(4, dtype=torch.long), torch.tensor([0, 1, 0, 1])):
                    actual = target(self.image, expert_index=routes, return_router=True)
                    self.assertEqual(actual[2].shape, (4, 2))
                    for a, b in zip(actual[:2], expected):
                        self.assertEqual(a.dtype, b.dtype)
                        torch.testing.assert_close(a, b, rtol=.01 if dtype else 1e-6, atol=.01 if dtype else 1e-6)
        before = copy.deepcopy(target.state_dict())
        invalid = {**checkpoint, 'ema': {**checkpoint['ema'], 'forensic_mix.weight': torch.zeros(1)}}
        with self.assertRaisesRegex(ValueError, 'Warm-start tensor differs'):
            init_experts_from_single(target, invalid, self.args, 'fixed')
        for key, value in before.items():
            self.assertTrue(torch.equal(value, target.state_dict()[key]))

    def test_shared_forensic_and_encoder_run_once_for_mixed_routes_with_finite_gradients(self):
        _, model, _ = self.parent_and_moe()
        model.train()
        counts, captured, handles = {}, [], []
        for name, module in [('encoder', model.net.encoder), ('forensic', model.forensic),
                             ('project', model.forensic.project), ('mix', model.forensic_mix)]:
            def count(module, inputs, output, name=name):
                counts[name] = counts.get(name, 0) + 1
                self.assertEqual(inputs[0].shape[0], 4)
            handles.append(module.register_forward_hook(count))
        handles.append(model.forensic.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach())))
        batch_counter = model.forensic.project[1].num_batches_tracked.item()
        routes = torch.tensor([0, 0, 1, 1])
        masks = torch.zeros(4, 1, 16, 16); masks[2:] = 1
        try:
            logits, cls, router = model(self.image, expert_index=routes, return_router=True)
            loss = F.binary_cross_entropy_with_logits(logits, masks) + .5 * F.binary_cross_entropy_with_logits(
                cls.flatten(), routes.float()) + .2 * F.cross_entropy(router, routes)
            loss.backward()
        finally:
            for hook in handles: hook.remove()
        self.assertEqual(counts, dict(encoder=1, forensic=1, project=1, mix=1))
        torch.testing.assert_close(captured[0], self.raw, rtol=0, atol=1e-7)
        self.assertEqual(model.forensic.project[1].num_batches_tracked.item(), batch_counter + 1)
        for module in (model.net.encoder, model.net.decoder, model.extra_decoders[0], model.forensic,
                       model.forensic_mix, model.router, model.net.classification_head):
            gradients = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
        self.assertFalse(torch.equal(model.net.segmentation_head.bias.grad, model.extra_segmentation_heads[0].bias.grad))

    def test_only_selected_decoder_and_segmentation_head_execute(self):
        _, model, _ = self.parent_and_moe()
        for expert in (0, 1):
            model.zero_grad(set_to_none=True)
            unused_decoder = model.extra_decoders[0] if expert == 0 else model.net.decoder
            unused_head = model.extra_segmentation_heads[0] if expert == 0 else model.net.segmentation_head
            with mock.patch.object(unused_decoder, 'forward', side_effect=AssertionError('Unselected decoder ran')), \
                    mock.patch.object(unused_head, 'forward', side_effect=AssertionError('Unselected head ran')):
                logits, _ = model(self.image, expert_index=torch.full((4,), expert, dtype=torch.long))
                logits.square().mean().backward()
            self.assertTrue(all(p.grad is None for p in unused_decoder.parameters()))
            self.assertTrue(all(p.grad is None for p in unused_head.parameters()))

    def test_state_reload_and_forced_head_posthoc_preserve_shared_fusion(self):
        _, model, checkpoint = self.parent_and_moe()
        with torch.no_grad():
            model.extra_segmentation_heads[0].bias.add_(.3)
        checkpoint.update(args=self.args, ema=model.state_dict(), best=dict(threshold=.5, cls_threshold=0, min_area=0, aic=.5))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'best.pth'
            torch.save(checkpoint, path)
            saved = torch.load(path, map_location='cpu', weights_only=False)
            restored = build_model(**self.options, num_experts=2).eval()
            restored.load_state_dict(saved['ema'], strict=True)
            with torch.no_grad():
                for a, b in zip(model(self.image), restored(self.image)):
                    self.assertTrue(torch.equal(a, b))
            for expert in (0, 1):
                exported = export_checkpoint(saved, f'head{expert}', saved['best'], {})
                self.assertTrue(exported['args']['forensic_fusion'])
                self.assertEqual(exported['args']['num_experts'], 1)
                single = build_model(**self.options).eval()
                single.load_state_dict(exported['model'], strict=True)
                with torch.no_grad():
                    expected = model(self.image, expert_index=torch.full((4,), expert, dtype=torch.long))
                    actual = single(self.image)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
                for key in model.state_dict():
                    if key.startswith(('forensic.', 'forensic_mix.')):
                        self.assertTrue(torch.equal(exported['model'][key], model.state_dict()[key]))
            soup = convert_expert_state(saved['ema'], 'soup05')
            single.load_state_dict(soup, strict=True)

    def test_legacy_false_and_single_fusion_retain_exact_forward_and_state_keys(self):
        for fusion, experts in ((False, 1), (False, 2), (True, 1)):
            model = build_model(**{**self.options, 'forensic_fusion': fusion}, num_experts=experts).eval()
            if fusion:
                with torch.no_grad(): model.forensic_mix.weight.normal_(std=.02)
            with torch.no_grad():
                x = self.image * model.normalization_gain + model.normalization_bias
                if fusion:
                    features = model.net.encoder(x)
                    decoded = model.net.decoder(features)
                    noise = F.interpolate(model.forensic(self.image * model.raw_std + model.raw_mean),
                                          decoded.shape[-2:], mode='bilinear', align_corners=False)
                    expected = model.net.segmentation_head(decoded + model.forensic_mix(noise)), model.net.classification_head(features[-1])
                else:
                    expected = model.net(model.stem(x))
                actual = model(self.image, expert_index=torch.zeros(4, dtype=torch.long) if experts == 2 else None)
                for a, b in zip(actual, expected): self.assertTrue(torch.equal(a, b))
            shared = {'net.' + k for k in model.net.state_dict()}
            shared |= {'forensic.' + k for k in model.forensic.state_dict()} | {'forensic_mix.' + k for k in model.forensic_mix.state_dict()} if fusion else {'stem.' + k for k in model.stem.state_dict()}
            if experts == 2:
                shared |= {prefix + k for prefix, module in [('router.', model.router),
                    ('extra_decoders.', model.extra_decoders), ('extra_segmentation_heads.', model.extra_segmentation_heads)] for k in module.state_dict()}
            self.assertEqual(set(model.state_dict()), shared)


if __name__ == '__main__':
    unittest.main()
