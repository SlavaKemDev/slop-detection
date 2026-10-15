import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from aic import roi, train
from aic.engine import collect_val_stats


class TinyRoiModel(torch.nn.Module):
    num_experts = 1

    def __init__(self, size):
        super().__init__()
        self.size, self.calls = size, []
        self.weight = torch.nn.Parameter(torch.tensor(.1))
        self.net = torch.nn.Module()
        self.net.encoder = torch.nn.Linear(1, 1)

    def forward(self, images):
        if images.shape[-1] != self.size:
            raise AssertionError('Wrong inference geometry')
        self.calls.append(images.shape[-1])
        positive = (images.mean((1, 2, 3)) > 0).float()
        logits = self.weight + positive * 4 - 2
        cls = self.weight + positive * 16 - 8 if self.size == 448 else self.weight.expand(len(images)) - 20
        return logits[:, None, None, None].expand(-1, 1, self.size, self.size), cls[:, None]


class RoiWarmTrainingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def fixture(self, root):
        rows = []
        for i in range(6):
            label = i % 2
            Image.fromarray(np.full((17, 23, 3), 255 * label, np.uint8)).save(root / f'image{i}.png')
            Image.fromarray(np.full((17, 23), 255 * label, np.uint8)).save(root / f'mask{i}.png')
            rows.append(dict(img_path=f'image{i}.png', mask_path=f'mask{i}.png', label=label,
                group=f'scene{i}', split='val' if i >= 4 else 'train', stage='stage1' if i < 2 else 'stage2',
                recompress=0, source='ps', kind='stage2_pos' if label else 'src_neg', area_frac=float(label)))
        index = root / 'index.csv'; pd.DataFrame(rows).to_csv(index, index=False)
        digest = hashlib.sha256(index.read_bytes()).hexdigest()
        args = ['train', '--data', str(root), '--index', str(index), '--prepared-index', '--native-val',
            '--encoder', 'tu-maxvit_tiny_tf_512.in1k', '--encoder-weights', 'none', '--encoder-normalization',
            '--forensic-fusion', '--decoder-channels', '64', '32', '16', '8', '8', '--positive-only-dice',
            '--size', '448', '--epochs', '6', '--batch-size', '2', '--epoch-samples', '2', '--num-workers', '0']
        with mock.patch.object(sys, 'argv', args): saved = vars(train.parse_args())
        source = TinyRoiModel(576)
        with torch.no_grad(): source.weight.fill_(.7)
        checkpoint = dict(args={**saved, 'size': 576, 'epochs': 16, 'encoder_weights': 'imagenet'},
            epoch=14, best=dict(aic=.9, threshold=.5, cls_threshold=.5, min_area=0.),
            manifest_sha256=digest, model={k: v + 10 for k, v in source.state_dict().items()},
            ema=copy.deepcopy(source.state_dict()))
        parent = root / 'parent/best.pth'; parent.parent.mkdir(); torch.save(checkpoint, parent)
        history = [dict(epoch=i, aic=.9 if i == 14 else .6) for i in range(1, 17)]
        parent.with_name('history.json').write_text(json.dumps(history))
        return args, parent, digest

    def test_same_parent_warm_a_and_b_joint_ema_preserve_provenance_and_embedded_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); args, parent, digest = self.fixture(root)
            original = parent.read_bytes(); source_sha = hashlib.sha256(original).hexdigest()
            built, frozen, epoch_models, adaptations = [], [], [], []

            def build(**kwargs):
                self.assertIsNone(kwargs['encoder_weights'])
                model = TinyRoiModel(kwargs['img_size']); built.append(model); return model

            def load_coarse(**kwargs):
                self.assertIsNone(kwargs['encoder_weights'])
                model = TinyRoiModel(448); frozen.append(model); return model

            def transfer(model, checkpoint, target, manifest, history):
                self.assertEqual(manifest, digest)
                self.assertEqual([r['epoch'] for r in history], list(range(1, 17)))
                self.assertTrue(target['roi_warm_start'])
                model.load_state_dict(checkpoint['ema'])
                adaptations.append(model)
                return dict(recipe='maxvit576_ema_to_roi', parent_epoch=14, parent_epochs=16,
                    source_state='ema', source_size=576, target_size=target['size'],
                    resized_bias_tables=22, manifest_sha256=digest)

            def epoch(model, loader, criterion, optimizer, scheduler, device, scaler, ema, amp, **kwargs):
                if model not in epoch_models:
                    if model in adaptations:
                        self.assertAlmostEqual(model.weight.item(), .7, places=6)
                        self.assertAlmostEqual(ema.module.weight.item(), .7, places=6)
                    epoch_models.append(model)
                owned = {id(p) for group in optimizer.param_groups for p in group['params']}
                self.assertEqual(owned, {id(p) for p in model.parameters()})
                if loader.dataset.cfg.native_crop:
                    self.assertTrue(owned.isdisjoint(id(p) for p in frozen[-1].parameters()))
                    self.assertFalse(frozen[-1].training)
                    self.assertTrue(all(not p.requires_grad for p in frozen[-1].parameters()))
                optimizer.zero_grad(); sum(p.sum() for p in model.parameters()).backward(); optimizer.step()
                with torch.no_grad(): ema.module.weight.fill_(.3)
                return dict(total=1.)

            def collect(model, loader, *values, **kwargs):
                self.assertEqual(training.call_count, validation.call_count)  # No pre-training B/parent-AIC replay.
                if model.size == 384:
                    self.assertIn('native_predict', kwargs)
                stats = collect_val_stats(model, loader, *values, **kwargs)
                self.assertGreater(stats.cls_prob[1], .99)  # Frozen A's gate; B's own cls is always negative.
                return stats

            with mock.patch.object(roi, 'ROI_MANIFEST_SHA256', digest), \
                    mock.patch.object(train.torch.cuda, 'is_available', return_value=False), \
                    mock.patch.object(train, 'build_model', side_effect=build), \
                    mock.patch('aic.model.build_model', side_effect=load_coarse), \
                    mock.patch.object(train, 'init_roi_from_576', side_effect=transfer) as adapter, \
                    mock.patch.object(train, 'init_experts_from_single', side_effect=AssertionError('Old warm path')), \
                    mock.patch.object(train, 'warmstart_validation', side_effect=AssertionError('Same-AIC replay is invalid')), \
                    mock.patch.object(train, 'train_one_epoch', side_effect=epoch) as training, \
                    mock.patch.object(train, 'collect_val_stats', side_effect=collect) as validation:
                warm = ['--roi-warm-start', '--init-from', str(parent), '--init-from-ema']
                with mock.patch.object(sys, 'argv', args + warm + ['--out', str(root / 'A')]): train.main()
                a = torch.load(root / 'A/best.pth', weights_only=False)
                with mock.patch.object(sys, 'argv', args + warm + ['--out', str(root / 'B'), '--size', '384',
                        '--native-crop', '--roi-coarse-checkpoint', str(root / 'A/best.pth')]): train.main()
                b = torch.load(root / 'B/last.pth', weights_only=False)
                self.assertEqual((training.call_count, validation.call_count, adapter.call_count), (12, 12, 2))
                self.assertEqual(len(frozen[0].calls), 12)
                self.assertEqual(parent.read_bytes(), original)
                for name, checkpoint in (('A', a), ('B', b)):
                    initial = json.loads((root / name / 'initial.json').read_text())
                    self.assertEqual(initial, checkpoint['initialization'])
                    self.assertEqual(initial['parent_checkpoint_sha256'], source_sha)
                    self.assertEqual(initial['validation_semantics'], 'geometry_changed_no_parent_AIC_replay')
                    self.assertNotIn('aic', initial)
                self.assertEqual(b['roi_coarse']['initialization'], a['initialization'])
                self.assertNotEqual(b['roi_coarse']['source_checkpoint_sha256'], source_sha)
                resume = {**b, 'epoch': 5, 'history': b['history'][:5]}
                resume_path = root / 'B/resume5.pth'; torch.save(resume, resume_path)
                parent.unlink(); (root / 'A/best.pth').unlink()
                for name, extra in (('A', []), ('B', ['--size', '384', '--native-crop'])):
                    source = root / 'A/last.pth' if name == 'A' else resume_path
                    with mock.patch.object(sys, 'argv', args + ['--roi-warm-start', '--out', str(root / f'{name}-resume'),
                            '--resume', str(source)] + extra): train.main()
                    initial = json.loads((root / f'{name}-resume/initial.json').read_text())
                    self.assertEqual(initial, (a if name == 'A' else b)['initialization'])
                resumed = torch.load(root / 'B-resume/last.pth', weights_only=False)
                self.assertEqual(resumed['initialization'], b['initialization'])
                self.assertEqual(resumed['roi_coarse']['initialization'], a['initialization'])
                self.assertEqual(resumed['epoch'], 6)
                self.assertEqual((training.call_count, adapter.call_count), (13, 2))

    def test_invalid_warm_flags_and_resume_provenance_fail_before_optimizer_load_or_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); args, parent, digest = self.fixture(root)
            for flags in (['--roi-warm-start'], ['--roi-warm-start', '--init-from', str(parent)],
                          ['--roi-warm-start', '--init-from', str(parent), '--init-from-ema', '--size', '576'],
                          ['--roi-warm-start', '--init-from', str(parent), '--init-from-ema', '--encoder-weights', 'imagenet']):
                with self.subTest(flags=flags), mock.patch.object(sys, 'argv', args + flags), \
                        mock.patch.object(train, 'build_model') as builder, self.assertRaises(ValueError):
                    train.main()
                builder.assert_not_called()
            old = torch.load(parent, weights_only=False)
            old['args'].update(size=448, epochs=6, encoder_weights='none', roi_warm_start=True)
            bad = root / 'bad-resume.pth'; torch.save(old, bad)
            for flags, message in (([], 'roi_warm_start'), (['--roi-warm-start'], 'provenance')):
                original = bad.read_bytes()
                with mock.patch.object(roi, 'ROI_MANIFEST_SHA256', digest), \
                        mock.patch.object(sys, 'argv', args + ['--resume', str(bad), '--out', str(root / 'invalid')] + flags), \
                        mock.patch.object(train.torch.cuda, 'is_available', return_value=False), \
                        mock.patch.object(train, 'build_model', return_value=TinyRoiModel(448)), \
                        mock.patch.object(torch.optim.AdamW, 'load_state_dict') as load, \
                        mock.patch.object(train, 'train_one_epoch') as epoch, mock.patch.object(torch, 'save') as save, \
                        self.assertRaisesRegex(ValueError, message): train.main()
                load.assert_not_called(); epoch.assert_not_called(); save.assert_not_called()
                self.assertEqual(bad.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
