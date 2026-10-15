import argparse
import hashlib
import json
import math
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

from aic import predict
from aic.model import build_model
from scripts import benchmark_final as bench
from scripts import log_final_submission as logger
from tests.test_forensic_fusion import TinyUnet


class MeanExpertInferenceTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.unet = mock.patch('aic.model.smp.Unet', side_effect=TinyUnet)
        self.unet.start()
        self.addCleanup(self.unet.stop)
        self.download = mock.patch('aic.model.smp.encoders.hf_hub_download', side_effect=AssertionError('No download'))
        self.download.start()
        self.addCleanup(self.download.stop)

    def checkpoint(self):
        model = build_model(encoder='fixture', encoder_weights=None, num_experts=2,
                            forensic_fusion=True, decoder_channels=(4,)).eval()
        with torch.no_grad():
            for head, probability in [(model.net.segmentation_head, .1), (model.extra_segmentation_heads[0], .7)]:
                head.weight.zero_(); head.bias.fill_(math.log(probability/(1-probability)))
            model.router.weight.zero_(); model.router.bias.copy_(torch.tensor([1., -1.]))
            model.net.classification_head[-1].weight.zero_(); model.net.classification_head[-1].bias.zero_()
        return dict(args=dict(encoder='fixture', decoder='unet', size=8, no_forensic_stem=False,
            num_experts=2, forensic_fusion=True, decoder_channels=[4], channels_last=True),
            model=model.state_dict(), ema=None, epoch=6,
            best=dict(aic=.8, threshold=.37, cls_threshold=0., min_area=0.))

    @staticmethod
    def inputs(root):
        for name, shape in [('edited.png', (11, 7)), ('clean.png', (5, 9))]:
            Image.fromarray(np.full((*shape, 3), 128, np.uint8)).save(root/name)
        csv = root/'rows.csv'; csv.write_text('img_path\nedited.png\nclean.png\n')
        index = root/'index.csv'
        pd.DataFrame([dict(img_path=name, label=label, stage='stage2', split='val', group='scene')
                      for name, label in [('edited.png', 1), ('clean.png', 0)]]).to_csv(index, index=False)
        return csv, index

    def test_saved_policy_replays_probability_mean_native_masks_and_shared_scalar_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); csv,_=self.inputs(root); checkpoint=self.checkpoint()
            for flag, cls_gate, expected in [(None, 0., 0), (False, 0., 0), (True, 0., 255), (True, .6, 0)]:
                with self.subTest(flag=flag, cls_gate=cls_gate):
                    saved=dict(checkpoint['args'])
                    if flag is not None: saved['mean_experts']=flag
                    path=root/'frozen.pth'; torch.save({**checkpoint, 'args':saved,
                        'best':{**checkpoint['best'], 'cls_threshold':cls_gate}}, path)
                    args=argparse.Namespace(checkpoint=path, threshold=None, cls_threshold=None, min_area=None,
                        use_ema=True, data=str(root), test_csv=csv, path_prefix='', batch_size=2, num_workers=0,
                        out=root/f'out-{flag}-{cls_gate}', zip=False)
                    with mock.patch.object(predict,'parse_args',return_value=args), \
                            mock.patch.object(predict.torch.cuda,'is_available',return_value=False), \
                            mock.patch.object(predict,'build_model',wraps=build_model) as builder:
                        predict.main()
                    self.assertEqual(builder.call_args.kwargs.get('mean_experts'), True if flag is True else None)
                    self.assertIsNone(builder.call_args.kwargs['encoder_weights'])
                    for name,shape in [('edited',(11,7)),('clean',(5,9))]:
                        with Image.open(args.out/f'predictions/{name}_pred.png') as mask:
                            self.assertEqual(mask.mode,'L')
                            np.testing.assert_array_equal(np.asarray(mask),np.full(shape,expected,np.uint8))

    def test_benchmark_profiles_dense_model_once_without_forced_expert_and_records_true_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); _,index=self.inputs(root); checkpoint=self.checkpoint()
            checkpoint['args']['mean_experts']=True
            checkpoint['manifest_sha256']=hashlib.sha256(index.read_bytes()).hexdigest()
            args=argparse.Namespace(checkpoint=root/'frozen.pth', data=str(root), index=index,
                                    out=root/'benchmark.json', device='cpu')
            models=[]; calls=[]
            def build(**kwargs):
                model=build_model(**kwargs)
                model.register_forward_hook(lambda *a:calls.append(1))
                models.append(model); return model
            with mock.patch.object(bench,'build_model',side_effect=build) as builder, \
                    mock.patch.object(bench,'SelectedExpert',side_effect=AssertionError('No forced route')), \
                    mock.patch.object(bench,'strict_gflops',wraps=bench.strict_gflops) as profile:
                result=bench.benchmark(args,checkpoint)
            profile.assert_called_once_with(models[0],8,'cpu')
            self.assertEqual(len(calls),6)  # One profile + three warmups + two actual RGBs.
            self.assertTrue(builder.call_args.kwargs['mean_experts'])
            self.assertEqual(result['model']['mean_experts'],True)
            self.assertEqual(len(result['strict_gflops_by_expert']),1)
            self.assertTrue(0<result['strict_gflops_max']<100)
            self.assertEqual([row['predicted_area'] for row in result['samples']],[1.,1.])
            self.assertFalse(result['hardware']['h100_80gb'])

    @staticmethod
    def logging_inputs(root):
        (root/'comet.json').write_text(json.dumps(dict(key='offline')))
        submission=root/'submission.zip'; submission.write_bytes(b'synthetic already-validated ZIP')
        validation=root/'validation.json'
        validation.write_text(json.dumps(dict(submission=str(submission),rows=2,png_masks=2,
            coverage_and_order_verified=True,png_mode_and_binary_verified=True,native_sizes_verified=True,
            submission_sha256=hashlib.sha256(submission.read_bytes()).hexdigest())))
        return submission,validation

    def test_submission_metadata_records_true_only_and_preserves_legacy_absence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); submission,validation=self.logging_inputs(root); checkpoint=self.checkpoint()
            experiment=mock.Mock(url='offline'); constructor=mock.Mock(return_value=experiment)
            for flag in (None,False,True):
                saved=dict(checkpoint['args'])
                if flag is not None:saved['mean_experts']=flag
                torch.save({**checkpoint,'args':saved},root/'best.pth')
                with mock.patch.dict(sys.modules,comet_ml=types.SimpleNamespace(ExistingExperiment=constructor)):
                    metadata=logger.log_submission(root,submission,validation)
                self.assertEqual(metadata.get('mean_experts'),True if flag is True else None)
                self.assertEqual(metadata['num_experts'],2)
                self.assertEqual(metadata['threshold'],.37)

    def test_malformed_bool_or_route_thresholds_reject_before_model_data_or_comet(self):
        checkpoint=self.checkpoint()
        cases=[({'mean_experts':flag}, {}) for flag in (None,0,1,'True')]
        cases += [({'mean_experts':True},{'threshold_expert0':.2,'threshold_expert1':.8}),
                  ({'mean_experts':True,'num_experts':1},{}),
                  ({'mean_experts':True,'roi_policy':{'version':2}}, {})]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); submission,validation=self.logging_inputs(root)
            for overrides,best_extra in cases:
                bad={**checkpoint,'args':{**checkpoint['args'],**overrides},'best':{**checkpoint['best'],**best_extra}}
                with self.subTest(overrides=overrides,best=best_extra):
                    with mock.patch.object(predict,'parse_args',return_value=argparse.Namespace(checkpoint='unused')), \
                            mock.patch.object(predict.torch,'load',return_value=bad), \
                            mock.patch.object(predict,'build_model') as builder, mock.patch.object(predict,'make_source') as source:
                        with self.assertRaises(ValueError):predict.main()
                    builder.assert_not_called(); source.assert_not_called()
                    with mock.patch.object(bench,'build_model') as builder,mock.patch.object(bench,'make_source') as source:
                        with self.assertRaises(ValueError):bench.benchmark(None,bad)
                    builder.assert_not_called(); source.assert_not_called()
                    torch.save(bad,root/'best.pth'); constructor=mock.Mock()
                    with mock.patch.dict(sys.modules,comet_ml=types.SimpleNamespace(ExistingExperiment=constructor)):
                        with self.assertRaises(ValueError):logger.log_submission(root,submission,validation)
                    constructor.assert_not_called()


if __name__=='__main__':unittest.main()
