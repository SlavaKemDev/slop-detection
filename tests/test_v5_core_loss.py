import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch
import torch.nn.functional as F
from segmentation_models_pytorch.losses import LovaszLoss

from aic import train
from aic.engine import cosine_scheduler_with_warmup
from aic.losses import SegmentationLoss
from scripts import diagnose_training_resume as diagnostic


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.5))

    def forward(self, image):
        return self.weight.expand(len(image), 1, 2, 3), self.weight.expand(len(image), 1)


class V5CoreLossTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def fixture(self, dtype=torch.float32):
        logits = torch.linspace(-2., 2., 30, dtype=dtype).reshape(5, 1, 2, 3)
        logits[1] = -8.
        logits[3] = torch.logit(torch.tensor(.008, dtype=dtype))
        logits.requires_grad_()
        target = torch.zeros_like(logits)
        target[0, 0, 0, :2] = 1
        target[2, 0, 1, :] = 1
        target[4, 0, 1, 0] = .25  # Soft nonempty GT enters BCE/Dice, not hard Lovasz.
        cls = torch.tensor([.2, -1., .5, -.8, .1], dtype=dtype, requires_grad=True)
        return logits, cls, target, torch.tensor([1., 0., 1., 0., 1.], dtype=dtype)

    def dice_reference(self, logits, target):
        probs = logits.sigmoid()
        return 1 - ((2 * (probs * target).sum((1, 2, 3)) + 1) /
                    (probs.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)).mean()

    def test_disabled_loss_and_gradients_are_bitwise_legacy_including_positive_dice_and_focal(self):
        for dtype in (torch.float32, torch.float64):
            for pos_only in (False, True):
                for focal in (False, True):
                    with self.subTest(dtype=dtype, pos_only=pos_only, focal=focal):
                        logits, cls, target, labels = self.fixture(dtype)
                        if focal:
                            pixel = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
                            probs = logits.sigmoid()
                            pixel = ((.25 * target + .75 * (1 - target)) *
                                     (1 - (probs * target + (1 - probs) * (1 - target))) ** 2.0 * pixel).mean()
                        else:
                            pixel = F.binary_cross_entropy_with_logits(logits, target)
                        positive = target.sum((1, 2, 3)) > 0
                        dice = self.dice_reference(logits[positive], target[positive]) if pos_only else self.dice_reference(logits, target)
                        image = F.binary_cross_entropy_with_logits(cls, labels)
                        expected = .7 * pixel + 1.2 * dice + .3 * image
                        actual, parts = SegmentationLoss(.7, 1.2, .3, focal, pos_only, v5_core_loss=False)(logits, cls, target, labels)
                        self.assertTrue(torch.equal(actual, expected))
                        for a, b in zip(torch.autograd.grad(actual, (logits, cls), retain_graph=True),
                                        torch.autograd.grad(expected, (logits, cls))):
                            self.assertTrue(torch.equal(a, b))
                        self.assertEqual(parts, dict(pixel=pixel.item(), dice=dice.item(), cls=image.item(), total=actual.item()))

    def test_enabled_matches_per_image_formula_and_smp_hard_positive_lovasz_gradients(self):
        for dtype in (torch.float32, torch.float64):
            logits, cls, target, labels = self.fixture(dtype)
            positive = target.sum((1, 2, 3)) > 0
            pixel = F.binary_cross_entropy_with_logits(logits[positive], target[positive], reduction='none').mean((1, 2, 3)).mean()
            dice = self.dice_reference(logits[positive], target[positive])
            hard = (target > .5).float()
            hard_indices = (hard.sum((1, 2, 3)) > 0).nonzero().flatten().tolist()
            lovasz = torch.stack([LovaszLoss('binary', per_image=True, from_logits=True)(
                logits[i:i+1].float(), hard[i:i+1]) for i in hard_indices]).mean()
            self.assertNotEqual(lovasz.item(), LovaszLoss('binary', per_image=False)(
                logits[hard_indices].float(), hard[hard_indices]).item())
            image_means = logits[labels < .5].sigmoid().mean((1, 2, 3))
            area = F.relu(image_means - .005).mean()
            self.assertGreater(area.item(), 0.)
            self.assertEqual(F.relu(image_means.mean() - .005).item(), 0.)  # Hinge before batch averaging.
            image = F.binary_cross_entropy_with_logits(cls, labels)
            expected = pixel + dice + .5 * lovasz + .1 * area + .5 * image
            criterion = SegmentationLoss(v5_core_loss=True)
            self.assertTrue(criterion.dice.pos_only)
            actual, parts = criterion(logits, cls, target, labels)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for a, b in zip(torch.autograd.grad(actual, (logits, cls), retain_graph=True),
                            torch.autograd.grad(expected, (logits, cls))):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(parts['lovasz'], lovasz.item())
            self.assertEqual(parts['neg_area'], area.item())

    def test_all_negative_and_no_hard_positive_cases_keep_finite_graphs_and_classification(self):
        for probability in (.001, .02):
            logits = torch.logit(torch.full((2, 1, 2, 3), probability)).requires_grad_()
            cls = torch.tensor([-.4, .2], requires_grad=True)
            target, labels = torch.zeros_like(logits), torch.zeros(2)
            actual, parts = SegmentationLoss(v5_core_loss=True)(logits, cls, target, labels)
            image_loss = F.binary_cross_entropy_with_logits(cls, labels)
            expected = .1 * F.relu(logits.sigmoid().mean((1, 2, 3)) - .005).mean() + .5 * image_loss
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertEqual(torch.count_nonzero(logits.grad).item(), 0 if probability < .005 else logits.numel())
            torch.testing.assert_close(cls.grad, .5 * (cls.detach().sigmoid() - labels) / 2)
            self.assertEqual([parts[k] for k in ('pixel', 'dice', 'lovasz')], [0., 0., 0.])
        logits, cls, target, labels = self.fixture()
        target = target.clamp(max=.25)
        loss, parts = SegmentationLoss(v5_core_loss=True)(logits, cls, target, torch.ones_like(labels))
        loss.backward()
        self.assertEqual(parts['lovasz'], 0.)
        self.assertEqual(parts['neg_area'], 0.)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_cpu_bfloat16_and_fixed_bundle_guards(self):
        logits, cls, target, labels = self.fixture(torch.bfloat16)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss, parts = SegmentationLoss(v5_core_loss=True)(logits, cls, target, labels)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.isfinite(cls.grad).all())
        self.assertGreater(parts['lovasz'], 0)
        for kwargs in [dict(bce_weight=.5), dict(dice_weight=.5), dict(cls_weight=1), dict(use_focal=True)]:
            with self.assertRaisesRegex(ValueError, 'v5_core_loss requires'):
                SegmentationLoss(v5_core_loss=True, **kwargs)
        for flag in (False, True):
            with mock.patch('sys.argv', ['train', '--data', 'unused', '--index', 'unused'] + (['--v5-core-loss'] if flag else [])):
                self.assertIs(train.parse_args().v5_core_loss, flag)

    def test_diagnostic_replays_saved_core_flag_and_legacy_missing_flag(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); index = root / 'index.csv'; checkpoint_path = root / 'last.pth'
                pd.DataFrame([dict(stage='stage2', split='train', group=str(i), label=i, source='ps', mask_path='')
                              for i in (0, 1)]).to_csv(index, index=False)
                checkpoint_path.write_bytes(b'synthetic checkpoint')
                with mock.patch('sys.argv', ['train', '--data', str(root), '--index', str(index),
                     '--prepared-index', '--batch-size', '2', '--epoch-samples', '2', '--epochs', '1']
                     + (['--v5-core-loss'] if enabled else [])):
                    saved = vars(train.parse_args())
                if not enabled: saved.pop('v5_core_loss')
                model = TinyModel(); optimizer = train.build_optimizer(model, saved['lr'], saved['weight_decay'])
                scheduler = cosine_scheduler_with_warmup(optimizer, 1, 0)
                checkpoint = dict(args=saved, epoch=1, model=model.state_dict(), ema=model.state_dict(),
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler={}, amp_dtype='bfloat16',
                    manifest_sha256=hashlib.sha256(index.read_bytes()).hexdigest())
                target = torch.zeros(2, 1, 2, 3); target[1, 0, 0, 0] = 1
                batch = dict(image=torch.ones(2, 3, 2, 3), mask=target, label=torch.tensor([0., 1.]))
                experiment = mock.Mock(url='https://example.invalid/synthetic')
                sdk = types.SimpleNamespace(Experiment=mock.Mock(return_value=experiment))
                command = ['diagnostic', '--checkpoint', str(checkpoint_path), '--index', str(index),
                           '--data', str(root), '--out', str(root / 'diagnostic'), '--steps', '1', '--num-workers', '0']
                with mock.patch('sys.argv', command), mock.patch.dict(sys.modules, comet_ml=sdk), \
                        mock.patch.dict('os.environ', COMET_API_KEY='synthetic', COMET_WORKSPACE='synthetic'), \
                        mock.patch.object(diagnostic.torch, 'load', return_value=checkpoint), \
                        mock.patch.object(diagnostic.torch.cuda, 'is_available', return_value=False), \
                        mock.patch.object(diagnostic, 'build_model', side_effect=lambda **kwargs: TinyModel()), \
                        mock.patch.object(diagnostic, 'make_source'), mock.patch.object(diagnostic, 'ManipulationDataset'), \
                        mock.patch.object(diagnostic, 'make_balanced_sampler', return_value=[0, 1]), \
                        mock.patch.object(diagnostic, 'DataLoader', return_value=[batch]):
                    diagnostic.main()
                report = json.loads((root / 'diagnostic/diagnostic.json').read_text())
                self.assertIs(report['v5_core_loss'], enabled)
                for case in report['cases'].values():
                    self.assertEqual(case['successful_steps'], 1, case)
                    self.assertEqual('lovasz' in case['batches'][0]['loss_parts'], enabled)
                experiment.end.assert_called_once()


if __name__ == '__main__':
    unittest.main()
