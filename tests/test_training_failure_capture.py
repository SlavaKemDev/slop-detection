import copy
import hashlib
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from aic import train
from aic.engine import make_training_failure_capture, train_one_epoch
from aic.model import ModelEma
from scripts.diagnose_training_resume import validate_capture


class CaptureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm2d(3)
        self.head = torch.nn.Conv2d(3, 1, 1)
        self.register_buffer('nonpersistent', torch.tensor(3.), persistent=False)

    def forward(self, image):
        mask = self.head(self.bn(image))
        return mask, mask.mean((2, 3))


class TrainingFailureCaptureTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.index = pd.DataFrame(dict(img_path=['train/a', 'train/b'], split=['train', 'train']))
        self.batch = dict(image=torch.ones(2, 3, 4, 4), mask=torch.zeros(2, 1, 4, 4),
                          label=torch.zeros(2), index=torch.tensor([0, 1]))
        self.meta = dict(manifest_sha256='a' * 64, checkpoint_sha256='b' * 64,
                         model_args=dict(channels_last=True), amp_dtype='bfloat16', fp32_batchnorm=False)

    @staticmethod
    def criterion(mask, cls, target, label):
        value = mask.square().mean() + cls.square().mean()
        return value, dict(total=value.detach().item())

    def test_capture_restores_pre_forward_buffers_rng_and_propagates_original_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = CaptureModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
            ema = ModelEma(model)
            before = copy.deepcopy(model.state_dict())
            rng = torch.get_rng_state().clone()
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            path = Path(temporary) / 'capture.pth'
            capture = make_training_failure_capture(path, self.index, self.meta, 'cpu')
            original = RuntimeError('non-finite gradient norm')
            with mock.patch('aic.engine.clip_gradients', side_effect=original), \
                    mock.patch.object(optimizer, 'step', wraps=optimizer.step) as step, \
                    mock.patch.object(scheduler, 'step', wraps=scheduler.step) as schedule, \
                    mock.patch.object(ema, 'update', wraps=ema.update) as update, \
                    self.assertRaises(RuntimeError) as caught:
                train_one_epoch(model, [self.batch], self.criterion, optimizer, scheduler, 'cpu',
                                torch.amp.GradScaler('cpu', enabled=False), ema, failure_capture=capture)
            self.assertIs(caught.exception, original)
            step.assert_not_called(); schedule.assert_not_called(); update.assert_not_called()
            saved = torch.load(path, map_location='cpu', weights_only=False)
            validate_capture(saved, self.index, self.meta['manifest_sha256'], self.meta['checkpoint_sha256'])
            self.assertFalse(path.with_suffix('.partial').exists())
            self.assertEqual(saved['model'].keys(), before.keys())
            CaptureModel().load_state_dict(saved['model'], strict=True)
            for name, value in before.items():
                self.assertTrue(torch.equal(saved['model'][name], value), name)
            self.assertFalse(torch.equal(model.bn.running_mean, before['bn.running_mean']))
            self.assertTrue(torch.equal(saved['rng']['torch'], rng))
            self.assertEqual(saved['rng']['python'], python_rng)
            self.assertTrue(np.array_equal(saved['rng']['numpy'][1], numpy_rng[1]))
            self.assertEqual(saved['metadata']['model_args'], self.meta['model_args'])
            self.assertEqual(saved['metadata']['step'], 1)
            self.assertTrue(torch.equal(saved['batch']['image'], self.batch['image']))

    def test_capture_write_failure_keeps_training_exception_and_prevents_optimizer_step(self):
        model = CaptureModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        original = RuntimeError('original clipping failure')
        save = mock.Mock(side_effect=OSError('disk full'))
        factory = mock.Mock(return_value=save)
        with mock.patch('aic.engine.clip_gradients', side_effect=original), \
                mock.patch.object(optimizer, 'step', wraps=optimizer.step) as step, \
                self.assertRaises(RuntimeError) as caught:
            train_one_epoch(model, [self.batch], self.criterion, optimizer, None, 'cpu',
                            torch.amp.GradScaler('cpu', enabled=False), failure_capture=factory)
        self.assertIs(caught.exception, original)
        self.assertIn('disk full', original.__notes__[0])
        step.assert_not_called()
        factory.assert_called_once_with(model, self.batch, 0)
        save.assert_called_once_with(original)

    def test_success_has_identical_parameters_buffers_and_rng_and_does_not_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = CaptureModel()
            states = []
            rng = torch.get_rng_state().clone()
            for enabled in (False, True):
                model = copy.deepcopy(original)
                optimizer = torch.optim.SGD(model.parameters(), lr=.1)
                torch.set_rng_state(rng)
                options = dict(failure_capture=make_training_failure_capture(
                    Path(temporary) / 'capture.pth', self.index, self.meta, 'cpu')) if enabled else {}
                losses = train_one_epoch(model, [self.batch], self.criterion, optimizer, None, 'cpu',
                                         torch.amp.GradScaler('cpu', enabled=False), **options)
                states.append((copy.deepcopy(model.state_dict()), torch.get_rng_state(), losses))
            for name in states[0][0]:
                self.assertTrue(torch.equal(states[0][0][name], states[1][0][name]), name)
            self.assertTrue(torch.equal(states[0][1], states[1][1]))
            self.assertEqual(states[0][2], states[1][2])
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_existing_capture_partial_or_racing_destination_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'capture.pth'
            for occupied in (path, path.with_suffix('.partial')):
                occupied.write_bytes(b'preserve')
                with self.assertRaises(FileExistsError):
                    make_training_failure_capture(path, self.index, self.meta, 'cpu')
                self.assertEqual(occupied.read_bytes(), b'preserve')
                occupied.unlink()
            model = CaptureModel()
            save = make_training_failure_capture(path, self.index, self.meta, 'cpu')(model, self.batch, 0)
            path.write_bytes(b'racing evidence')
            with self.assertRaises(FileExistsError): save(RuntimeError('failure'))
            self.assertEqual(path.read_bytes(), b'racing evidence')
            self.assertTrue(path.with_suffix('.partial').is_file())

    def test_validation_rows_are_rejected_before_forward(self):
        with tempfile.TemporaryDirectory() as temporary:
            index = self.index.copy(); index.loc[0, 'split'] = 'val'
            capture = make_training_failure_capture(Path(temporary) / 'capture.pth', index, self.meta, 'cpu')
            with self.assertRaisesRegex(ValueError, 'TRAIN'):
                capture(CaptureModel(), self.batch, 0)

    def test_cli_requires_full_prepared_resume_before_loading_any_data(self):
        base = ['aic.train', '--data', 'unused', '--index', 'unused', '--capture-training-failure']
        for flags in ([], ['--resume', 'unused'], ['--resume', 'unused', '--prepared-index', '--limit-train', '1'],
                      ['--resume', 'unused', '--prepared-index', '--limit-val', '1']):
            with self.subTest(flags=flags), mock.patch.object(sys, 'argv', base + flags), \
                    mock.patch.object(train, 'make_source') as source, \
                    self.assertRaisesRegex(ValueError, 'full prepared-index resume'):
                train.main()
            source.assert_not_called()

    def test_resume_caller_preserves_exact_source_args_hash_and_runtime_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for i, split in enumerate(('train', 'train', 'train', 'train', 'val', 'val')):
                positive = i % 2 == 0
                stage = 'stage1' if i in (2, 3) else 'stage2'
                rows.append(dict(img_path=f'{i}.png', mask_path=f'{i}_mask.png' if positive else '',
                    label=int(positive), group=str(i), split=split, stage=stage,
                    kind=f'{stage}_pos' if positive else 'src_neg', recompress=0, source='ps',
                    area_frac=.1 if positive else 0.))
            index = root / 'index.csv'; pd.DataFrame(rows).to_csv(index, index=False)
            command = ['aic.train', '--data', str(root), '--index', str(index), '--prepared-index',
                       '--out', str(root / 'run'), '--epochs', '1', '--batch-size', '2', '--epoch-samples', '2',
                       '--size', '4', '--num-workers', '0', '--ema-decay', '0', '--encoder-weights', 'none']
            with mock.patch.object(sys, 'argv', command): source_args = vars(train.parse_args())
            source = root / 'source.pth'
            torch.save(dict(epoch=0, args=source_args, model=CaptureModel().state_dict(), history=[],
                            manifest_sha256=hashlib.sha256(index.read_bytes()).hexdigest()), source)
            source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
            original = RuntimeError('captured caller failure')
            def epoch(model, *args, **kwargs):
                kwargs['failure_capture'](model, self.batch, 0)(original)
                raise original
            with mock.patch.object(sys, 'argv', command + ['--resume', str(source), '--capture-training-failure']), \
                    mock.patch.object(train.torch.cuda, 'is_available', return_value=False), \
                    mock.patch.object(train, 'build_model', return_value=CaptureModel()), \
                    mock.patch.object(train, 'train_one_epoch', side_effect=epoch), \
                    self.assertRaises(RuntimeError) as caught:
                train.main()
            self.assertIs(caught.exception, original)
            capture = torch.load(root / 'run/failure_capture.pth', map_location='cpu', weights_only=False)
            metadata = capture['metadata']
            self.assertEqual(metadata['model_args'], source_args)
            self.assertEqual(metadata['checkpoint_sha256'], source_sha)
            self.assertEqual(metadata['epoch'], 1)
            self.assertEqual(metadata['checkpoint_epoch'], 0)
            self.assertTrue(metadata['runtime_training_args']['capture_training_failure'])
            self.assertEqual(metadata['runtime_training_args']['resume'], str(source))
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), source_sha)
            validate_capture(capture, pd.DataFrame(rows[:4]), metadata['manifest_sha256'], source_sha)


if __name__ == '__main__':
    unittest.main()
