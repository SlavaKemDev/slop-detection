import argparse
import copy
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from aic import predict, roi, train
from aic.engine import collect_val_stats
from scripts.benchmark_final import benchmark
from scripts.evaluate_final_thresholds import validate_parent
from scripts.log_final_submission import log_submission


class TinyPairModel(torch.nn.Module):
    num_experts = 1

    def __init__(self, coarse=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.1))
        self.net = torch.nn.Module()
        self.net.encoder = torch.nn.Linear(1, 1)
        self.coarse, self.calls = coarse, []

    def forward(self, images):
        self.calls.append((images.shape[-1], self.weight.item()))
        expected = 448 if self.coarse else 384
        if images.shape != (1, 3, expected, expected):
            raise AssertionError('Only one A448 and one B384 forward per native RGB')
        positive = (images.mean((1, 2, 3)) > 0).float()
        logits = self.weight + (positive * 4 - 2)
        cls = self.weight + (positive * 16 - 8) if self.coarse else self.weight.expand(1) - 20
        return logits[:, None, None, None].expand(-1, 1, expected, expected), cls[:, None]


class TrainedRoiIntegrationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def fixture(self, root):
        rows = []
        for i in range(6):
            label = i % 2
            Image.fromarray(np.full((17, 23, 3), 255 * label, np.uint8)).save(root / f'image{i}.png')
            Image.fromarray(np.full((17, 23), 255 * label, np.uint8)).save(root / f'mask{i}.png')
            rows.append(dict(img_path=f'image{i}.png', mask_path=f'mask{i}.png', label=label,
                group=f'scene{i}', split='val' if i >= 4 else 'train', stage='stage1' if i < 2 else 'stage2', recompress=0,
                source='ps', kind=('stage1_pos' if i < 2 else 'stage2_pos') if label else 'src_neg', area_frac=float(label)))
        index = root / 'index.csv'; pd.DataFrame(rows).to_csv(index, index=False)
        digest = hashlib.sha256(index.read_bytes()).hexdigest()
        arguments = ['train', '--data', str(root), '--index', str(index), '--prepared-index', '--native-val',
            '--encoder', 'tu-maxvit_tiny_tf_512.in1k', '--encoder-weights', 'imagenet', '--encoder-normalization',
            '--forensic-fusion', '--decoder-channels', '64', '32', '16', '8', '8', '--positive-only-dice',
            '--size', '384', '--epochs', '6', '--batch-size', '2', '--epoch-samples', '2', '--num-workers', '0',
            '--channels-last', '--encoder-lr-scale', '.2', '--out', str(root / 'fine')]
        with mock.patch('sys.argv', arguments): saved = vars(train.parse_args())
        a = TinyPairModel(coarse=True)
        coarse_args = {**saved, 'size': 448, 'native_crop': False}
        parent = dict(args=coarse_args, epoch=3, manifest_sha256=digest, amp_dtype='float16',
            model={k: v + 10 for k, v in a.state_dict().items()}, ema=copy.deepcopy(a.state_dict()),
            best=dict(aic=.6, threshold=.5, cls_threshold=.5, min_area=0))
        path = root / 'coarse' / 'best.pth'; path.parent.mkdir(); torch.save(parent, path)
        (path.parent / 'history.json').write_text(json.dumps([dict(epoch=i, aic=.6 if i == 3 else .5) for i in range(1, 7)]))
        return arguments, path, digest

    def test_joint_ema_training_embedded_resume_predict_benchmark_and_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); args, source, digest = self.fixture(root)
            source_bytes = source.read_bytes(); source_hash = hashlib.sha256(source_bytes).hexdigest()
            fine_models, coarse_models, evaluated, epochs = [], [], [], []
            def build_fine(**kwargs):
                model = TinyPairModel(); fine_models.append(model); return model
            def build_coarse(**kwargs):
                self.assertIsNone(kwargs['encoder_weights'])
                model = TinyPairModel(coarse=True); coarse_models.append(model); return model
            def epoch(model, loader, criterion, optimizer, scheduler, device, scaler, ema, amp, **kwargs):
                self.assertTrue(loader.dataset.cfg.native_crop)
                owned = {id(p) for group in optimizer.param_groups for p in group['params']}
                self.assertEqual(owned, {id(p) for p in model.parameters()})
                self.assertTrue(owned.isdisjoint(id(p) for p in coarse_models[-1].parameters()))
                self.assertTrue(all(not p.requires_grad for p in coarse_models[-1].parameters()))
                optimizer.zero_grad(); sum(p.sum() for p in model.parameters()).backward(); optimizer.step()
                epochs.append(ema.module)
                with torch.no_grad(): ema.module.weight.fill_(.2 + len(epochs) * .1)
                return dict(total=1.)
            def collect(model, loader, *positional, **kwargs):
                self.assertIs(model, epochs[-1])
                self.assertFalse(loader.dataset.cfg.native_crop)
                self.assertIn('native_predict', kwargs)
                stats = collect_val_stats(model, loader, *positional, **kwargs)
                evaluated.append(stats)
                self.assertLess(stats.cls_prob[0], .01)
                self.assertGreater(stats.cls_prob[1], .99)  # A's global gate, never B's crop classifier.
                return stats
            with mock.patch.object(roi, 'ROI_MANIFEST_SHA256', digest), \
                    mock.patch.object(train.torch.cuda, 'is_available', return_value=False), \
                    mock.patch.object(train, 'build_model', side_effect=build_fine), \
                    mock.patch('aic.model.build_model', side_effect=build_coarse), \
                    mock.patch.object(train, 'train_one_epoch', side_effect=epoch) as train_epoch, \
                    mock.patch.object(train, 'collect_val_stats', side_effect=collect):
                with mock.patch('sys.argv', args + ['--native-crop', '--roi-coarse-checkpoint', str(source)]): train.main()
                self.assertEqual(train_epoch.call_count, 6)
                checkpoint = torch.load(root / 'fine/best.pth', map_location='cpu', weights_only=False)
                self.assertEqual(checkpoint['epoch'], 1)
                self.assertAlmostEqual(checkpoint['ema']['weight'].item(), .3, places=6)
                self.assertNotEqual(checkpoint['model']['weight'].item(), checkpoint['ema']['weight'].item())
                self.assertEqual(checkpoint['roi_coarse']['source_checkpoint_sha256'], source_hash)
                self.assertFalse(any(k.startswith('roi_coarse') for k in checkpoint['model']))
                self.assertEqual(source.read_bytes(), source_bytes)
                self.assertEqual(len(coarse_models[0].calls), 12)
                self.assertEqual([x[0] for x in epochs[0].calls], [384] * 12)
                history = json.loads((root / 'fine/history.json').read_text())
                self.assertEqual(history[0]['joint_roi_aic'], checkpoint['best']['aic'])
                original = (root / 'fine/last.pth').read_bytes()
                with mock.patch('sys.argv', args + ['--resume', str(root / 'fine/last.pth')]), \
                        mock.patch.object(torch.optim.AdamW, 'load_state_dict') as load, \
                        self.assertRaisesRegex(ValueError, 'native_crop/joint ROI'):
                    train.main()
                load.assert_not_called()
                self.assertEqual((root / 'fine/last.pth').read_bytes(), original)
                source.unlink()  # Everything below must work without A's original checkpoint/history.
                with mock.patch('sys.argv', args + ['--native-crop', '--resume', str(root / 'fine/last.pth')]):
                    train.main()
                self.assertEqual(train_epoch.call_count, 6)  # Completed six-epoch resume loads embedded A only.
                self.assertEqual(len(coarse_models), 2)

            checkpoint['best'].update(threshold=.5, cls_threshold=.5, min_area=0.)
            path = root / 'bundle.pth'; torch.save(checkpoint, path)
            csv = root / 'rows.csv'; csv.write_text('img_path\nimage4.png\nimage5.png\n')
            prediction = argparse.Namespace(checkpoint=path, data=str(root), test_csv=csv, path_prefix='',
                out=root / 'predictions', batch_size=1, num_workers=0, use_ema=True, threshold=None,
                cls_threshold=None, min_area=None, zip=True)
            coarse = TinyPairModel(coarse=True); fine = TinyPairModel()
            with mock.patch.object(roi, 'ROI_MANIFEST_SHA256', digest), \
                    mock.patch.object(predict, 'parse_args', return_value=prediction), \
                    mock.patch.object(predict.torch.cuda, 'is_available', return_value=False), \
                    mock.patch.object(predict, 'build_model', return_value=fine), \
                    mock.patch('aic.model.build_model', return_value=coarse), \
                    mock.patch.object(predict, 'TestDataset', side_effect=AssertionError('Need native RGB')):
                predict.main()
            self.assertEqual([c[0] for c in coarse.calls], [448, 448])
            self.assertEqual([c[0] for c in fine.calls], [384, 384])
            for i in (4, 5):
                mask = np.asarray(Image.open(root / f'predictions/predictions/image{i}_pred.png'))
                self.assertEqual(mask.shape, (17, 23)); self.assertEqual(mask.max(), 255 if i == 5 else 0)
            benchmark_args = argparse.Namespace(checkpoint=path, data=str(root), index=root / 'index.csv', out=root / 'benchmark.json', device='cpu')
            with mock.patch.object(roi, 'ROI_MANIFEST_SHA256', digest), \
                    mock.patch('scripts.benchmark_final.build_model', return_value=TinyPairModel()), \
                    mock.patch('aic.model.build_model', return_value=TinyPairModel(coarse=True)), \
                    mock.patch('scripts.benchmark_final.strict_gflops', side_effect=roi.DUAL_ROI_GFLOPS_PASSES) as profile:
                report = benchmark(benchmark_args, checkpoint)
            self.assertEqual([call.args[1] for call in profile.call_args_list], [448, 384])
            self.assertEqual(report['strict_gflops_by_expert'], [sum(roi.DUAL_ROI_GFLOPS_PASSES)])
            self.assertEqual(report['model']['roi_coarse_source_sha256'], source_hash)
            (root / 'best.pth').write_bytes(path.read_bytes()); (root / 'comet.json').write_text('{"key":"synthetic"}')
            submission = root / 'predictions.zip'; validation = root / 'validation.json'
            validation.write_text(json.dumps(dict(submission=str(submission), submission_sha256=hashlib.sha256(submission.read_bytes()).hexdigest(),
                rows=2, png_masks=2, coverage_and_order_verified=True, png_mode_and_binary_verified=True, native_sizes_verified=True)))
            sdk = types.SimpleNamespace(ExistingExperiment=mock.Mock(return_value=mock.Mock(url='synthetic')))
            with mock.patch.object(roi, 'ROI_MANIFEST_SHA256', digest), mock.patch.dict(sys.modules, comet_ml=sdk):
                metadata = log_submission(root, submission, validation)
            self.assertEqual(metadata['roi_coarse_source_sha256'], source_hash)
            self.assertEqual(metadata['roi_model_gflops_sum'], 89.227078464)
            with self.assertRaisesRegex(ValueError, 'ROI checkpoints'):
                validate_parent(checkpoint, history=history)

    def test_invalid_or_partial_bundle_and_batch_reject_before_data_or_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); args, source, digest = self.fixture(root)
            parent = torch.load(source, weights_only=False)
            with mock.patch.object(roi, 'ROI_MANIFEST_SHA256', digest):
                payload = roi.create_roi_coarse_payload(parent, json.loads(source.with_name('history.json').read_text()), 'a' * 64)
            base = dict(args={**parent['args'], 'size':384, 'native_crop':True, 'roi_policy':dict(roi.DUAL_ROI_POLICY)},
                        manifest_sha256=digest, roi_coarse=payload, amp_dtype='float16', model=parent['model'], ema=parent['ema'])
            cases = [(dict(base, roi_coarse=None), 1), (base, 2),
                     ({**base, 'roi_coarse':{**payload, 'source_checkpoint_sha256':'bad'}},1),
                     ({**base, 'args':{**base['args'], 'native_crop':False}},1),
                     ({**base, 'args':{**base['args'], 'roi_policy':None}},1)]
            for checkpoint, batch in cases:
                path=root/'invalid.pth';torch.save(checkpoint,path)
                with mock.patch.object(roi,'ROI_MANIFEST_SHA256',digest), \
                        mock.patch.object(predict,'parse_args',return_value=argparse.Namespace(checkpoint=path,batch_size=batch)), \
                        mock.patch.object(predict,'build_model') as build, mock.patch.object(predict,'make_source') as source_mock, \
                        self.assertRaises(ValueError):
                    predict.main()
                build.assert_not_called();source_mock.assert_not_called()


if __name__ == '__main__':
    unittest.main()
