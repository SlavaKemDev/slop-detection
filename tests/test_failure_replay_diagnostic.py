import argparse
import copy
import hashlib
import json
import random
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from aic import train
from aic.engine import cosine_scheduler_with_warmup
from aic.losses import SegmentationLoss
from scripts import diagnose_training_resume as diag
from tests.test_resume_diagnostic import InvalidGradient, TinyModel


class BnFailure(torch.nn.Module):
    draws=[]
    def __init__(self, failure=False):
        super().__init__();self.weight=torch.nn.Parameter(torch.tensor(.5));self.bn=torch.nn.BatchNorm2d(3)
        self.dropout=torch.nn.Dropout(.25);self.failure=failure
    def forward(self, image):
        self.draws.append((random.random(),float(np.random.random()),float(torch.rand(())),float(self.bn.running_mean[0]),image.is_contiguous(memory_format=torch.channels_last)))
        value=InvalidGradient.apply(self.weight) if self.failure else self.weight
        mask=self.dropout(self.bn(image))[:,:1]*value
        return mask,mask.mean((2,3))


class FailureReplayTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        diag.set_seed(42)
        self.train=pd.DataFrame(dict(img_path=['train/a','train/b'],split=['train','train'],label=[1,1]))
        self.batch=dict(image=torch.ones(2,3,4,4),mask=torch.zeros(2,1,4,4),label=torch.zeros(2),index=torch.tensor([0,1]))
        self.saved=dict(encoder='fixture',decoder='unet',no_forensic_stem=True,num_experts=1,size=4,router_weight=.2,channels_last=True)
        self.meta=dict(manifest_sha256='a'*64,checkpoint_sha256='b'*64,model_args=self.saved,amp_dtype='bfloat16',fp32_batchnorm=False)

    def test_capture_is_pre_forward_bn_state_and_pre_optimizer_valid_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            for failure in ('backward','optimizer'):
                model=BnFailure(True) if failure=='backward' else TinyModel()
                opt=torch.optim.AdamW(model.parameters(),lr=.01)
                if failure=='optimizer':
                    model.weight.grad=torch.ones_like(model.weight);opt.step();opt.state[model.weight]['exp_avg_sq'].fill_(-1)
                before=copy.deepcopy(model.state_dict());path=Path(temporary)/(failure+'.pth')
                batch = self.batch if failure == 'backward' else {**self.batch, 'image': torch.ones(2,3,2,2), 'mask': torch.zeros(2,1,2,2)}
                result=diag.diagnose_case(model,opt,[batch],SegmentationLoss(),'cpu',capture_path=path,
                                         capture_metadata=self.meta,train_index=self.train)
                self.assertEqual(result['batches'][0]['failure_stage'],failure)
                capture=torch.load(path,map_location='cpu',weights_only=False)
                diag.validate_capture(capture,self.train,'a'*64,'b'*64)
                for k,v in before.items():self.assertTrue(torch.equal(capture['model'][k],v))
                if failure=='backward':self.assertFalse(torch.equal(model.bn.running_mean,before['bn.running_mean']))
                self.assertEqual(capture['metadata']['img_path'],['train/a','train/b'])
                self.assertIs(capture['metadata']['fp32_batchnorm'],False)
                self.assertTrue(torch.equal(capture['batch']['image'],batch['image']))
                self.assertFalse(path.with_suffix('.partial').exists())
                self.assertEqual(capture['rng']['cuda'],[])

    def test_same_materialized_batch_and_all_rng_reset_for_four_zero_update_replays(self):
        original=BnFailure();capture=dict(model=copy.deepcopy(original.state_dict()),batch=self.batch,
            rng=diag.rng_state('cpu'),metadata={**self.meta,'train_indices':[0,1],'img_path':['train/a','train/b']})
        BnFailure.draws=[];models=[]
        def build(**kwargs):
            model=BnFailure();models.append(model);return model
        with mock.patch.object(diag,'build_model',side_effect=build), \
                mock.patch.object(diag,'make_source',side_effect=AssertionError('No RGB loading')), \
                mock.patch.object(diag,'DataLoader',side_effect=AssertionError('No loader')), \
                mock.patch.object(diag,'clip_gradients',side_effect=AssertionError('No clipping/update')), \
                mock.patch.object(torch.cuda,'synchronize',side_effect=AssertionError('CPU guard')), \
                mock.patch.object(torch.cuda,'reset_peak_memory_stats',side_effect=AssertionError('CPU guard')), \
                mock.patch.object(torch.cuda,'max_memory_allocated',side_effect=AssertionError('CPU guard')), \
                mock.patch.object(torch.optim.SGD,'step',side_effect=AssertionError('No optimizer step')):
            result=diag.replay_failure(capture,self.saved,SegmentationLoss(),'cpu')
        self.assertEqual(list(result),['original_bf16_nhwc','fp32_nhwc','bf16_nchw','bf16_fp32_bn'])
        self.assertEqual([r[:4] for r in BnFailure.draws],[BnFailure.draws[0][:4]]*4)
        self.assertEqual([r[4] for r in BnFailure.draws],[True,True,False,True])
        self.assertIsNone(result['fp32_nhwc']['autocast'])
        for model,row in zip(models,result.values()):
            self.assertEqual(row['optimizer_steps'],0);self.assertEqual(row['successful_steps'],0)
            self.assertEqual(row['successful_backwards'],1)
            self.assertGreaterEqual(row['elapsed_seconds'],0)
            self.assertEqual(row['peak_cuda_allocated_bytes'],0)
            record=row['batches'][0]
            for k in ('nonfinite_inputs','nonfinite_state','nonfinite_gradients'):self.assertEqual(record[k],[])
            self.assertTrue(np.isfinite(record['finite_gradients_norm_fp64']))
            self.assertTrue(torch.equal(model.weight,capture['model']['weight']))
            self.assertFalse(model.bn._forward_hooks);self.assertFalse(model.bn._forward_pre_hooks)

    def test_setup_failure_is_recorded_and_other_replays_still_run(self):
        capture=dict(model=BnFailure().state_dict(),batch=self.batch,rng=diag.rng_state('cpu'))
        with mock.patch.object(diag,'diagnostic_model',side_effect=[BnFailure(),torch.OutOfMemoryError('synthetic FP32 fit failure'),BnFailure(),BnFailure()]):
            result=diag.replay_failure(capture,self.saved,SegmentationLoss(),'cpu')
        self.assertEqual(len(result),4)
        self.assertIn('OutOfMemoryError',result['fp32_nhwc']['error'])
        self.assertEqual(result['fp32_nhwc']['failure_stage'],'setup_or_replay')
        self.assertGreaterEqual(result['fp32_nhwc']['elapsed_seconds'],0)
        self.assertEqual(result['bf16_nchw']['successful_backwards'],1)
        self.assertTrue(all(c['optimizer_steps']==c['successful_steps']==0 for c in result.values()))

    def test_rejects_validation_ids_paths_and_changed_checkpoint_or_manifest(self):
        capture=dict(model=TinyModel().state_dict(),batch=self.batch,metadata={**self.meta,'train_indices':[0,1],'img_path':['train/a','train/b']})
        diag.validate_capture(capture,self.train,'a'*64,'b'*64) # Post-crop labels may differ from native labels.
        cases=[({'train_indices':[0,2]},self.train,'a'*64,'b'*64),({'img_path':['val/a','train/b']},self.train,'a'*64,'b'*64),
               ({},self.train.assign(split=['val','train']),'a'*64,'b'*64),({},self.train,'c'*64,'b'*64),({},self.train,'a'*64,'c'*64)]
        for meta,table,manifest,checkpoint in cases:
            with self.subTest(meta=meta,manifest=manifest,checkpoint=checkpoint),self.assertRaises(ValueError):
                diag.validate_capture({**capture,'metadata':{**capture['metadata'],**meta}},table,manifest,checkpoint)

    def test_optional_anomaly_names_the_original_failing_backward_operation(self):
        model=BnFailure();capture=dict(model=copy.deepcopy(model.state_dict()),batch=self.batch,rng=diag.rng_state('cpu'))
        with mock.patch.object(diag,'build_model',side_effect=lambda **kw:BnFailure(True)), warnings.catch_warnings(record=True):
            result=diag.replay_failure(capture,self.saved,SegmentationLoss(),'cpu',detect_anomaly=True)
        self.assertIn('InvalidGradientBackward',result['original_bf16_nhwc']['batches'][0]['error'])
        self.assertIn('weight',result['bf16_nchw']['batches'][0]['nonfinite_gradients'])
        self.assertTrue(all(c['optimizer_steps']==c['successful_steps']==0 for c in result.values()))

    def test_main_restores_native_crop_and_logs_only_json_and_numeric_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);index=root/'index.csv';checkpoint_path=root/'last.pth';checkpoint_path.write_bytes(b'toy')
            self.train.assign(stage='stage2',group=['0','1'],source='ps',mask_path='').to_csv(index,index=False)
            with mock.patch.object(sys,'argv',['train','--data','unused','--index',str(index),'--prepared-index',
                '--size','384','--native-crop','--channels-last','--epoch-samples','2','--batch-size','2','--epochs','1']):saved=vars(train.parse_args())
            model=TinyModel();optimizer=train.build_optimizer(model,saved['lr'],saved['weight_decay'])
            scheduler=cosine_scheduler_with_warmup(optimizer,1,0)
            checkpoint=dict(args=saved,model=model.state_dict(),ema=model.state_dict(),epoch=1,amp_dtype='bfloat16',
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler={},manifest_sha256=hashlib.sha256(index.read_bytes()).hexdigest())
            batch={**self.batch,'image':torch.ones(2,3,2,2),'mask':torch.zeros(2,1,2,2)}
            experiment=mock.Mock(url='offline');constructor=mock.Mock(return_value=experiment)
            command=['diag','--checkpoint',str(checkpoint_path),'--index',str(index),'--data','unused','--out',str(root/'out'),'--steps','1','--num-workers','0']
            with mock.patch.object(sys,'argv',command),mock.patch.dict(sys.modules,comet_ml=types.SimpleNamespace(Experiment=constructor)), \
                    mock.patch.dict('os.environ',COMET_API_KEY='synthetic',COMET_WORKSPACE='synthetic'), \
                    mock.patch.object(diag.torch,'load',return_value=checkpoint),mock.patch.object(diag.torch.cuda,'is_available',return_value=False), \
                    mock.patch.object(diag,'make_source'),mock.patch.object(diag,'ManipulationDataset') as dataset, \
                    mock.patch.object(diag,'make_balanced_sampler',return_value=[0,1]),mock.patch.object(diag,'DataLoader',return_value=[batch]), \
                    mock.patch.object(diag,'build_model',side_effect=lambda **kw:TinyModel()):diag.main()
            self.assertTrue(all(c.args[-1].native_crop for c in dataset.call_args_list))
            report=json.loads((root/'out/diagnostic.json').read_text());self.assertTrue(report['native_crop'])
            experiment.set_name.assert_called_once_with('roi-native-crop-numerical-diagnostic')
            self.assertEqual(experiment.log_metrics.call_count,3)
            for call in experiment.log_metrics.call_args_list:
                values=call.args[0];self.assertEqual(list(values.values())[:3],[1,0,1]);self.assertTrue(any(k.endswith('/norm_fp64') for k in values))
            self.assertEqual(experiment.log_asset.call_count,1)
            self.assertEqual(Path(experiment.log_asset.call_args.args[0]).name,'diagnostic.json')
            self.assertTrue(all(v is False for k,v in constructor.call_args.kwargs.items() if k not in ('project_name','workspace')))
            self.assertFalse((root/'out/failure_capture.pth').exists())
            # The CLI replay never constructs a source/loader and publishes only the JSON.
            torch.save(checkpoint,checkpoint_path)
            capture=dict(model=copy.deepcopy(model.state_dict()),batch=batch,rng=diag.rng_state('cpu'),
                metadata={**self.meta,'model_args':saved,'manifest_sha256':checkpoint['manifest_sha256'],
                    'checkpoint_sha256':hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                    'train_indices':[0,1],'img_path':['train/a','train/b']})
            capture_path=root/'captured.pth';torch.save(capture,capture_path)
            command[command.index('--out')+1]=str(root/'replay')
            command+=['--replay-failure',str(capture_path)]
            experiment.reset_mock();constructor.reset_mock()
            with mock.patch.object(sys,'argv',command),mock.patch.dict(sys.modules,comet_ml=types.SimpleNamespace(Experiment=constructor)), \
                    mock.patch.dict('os.environ',COMET_API_KEY='synthetic',COMET_WORKSPACE='synthetic'), \
                    mock.patch.object(diag.torch.cuda,'is_available',return_value=False), \
                    mock.patch.object(diag,'make_source',side_effect=AssertionError('No source')), \
                    mock.patch.object(diag,'DataLoader',side_effect=AssertionError('No loader')), \
                    mock.patch.object(diag,'build_model',side_effect=lambda **kw:TinyModel()):diag.main()
            report=json.loads((root/'replay/diagnostic.json').read_text())
            self.assertEqual(report['fresh_optimizer_policy'],'no optimizer updates; gradients only')
            self.assertEqual(len(report['cases']),4)
            self.assertTrue(all(c['optimizer_steps']==c['successful_steps']==0 for c in report['cases'].values()))
            self.assertEqual(experiment.log_metrics.call_count,4)
            self.assertEqual(experiment.log_asset.call_count,1)
            self.assertEqual(Path(experiment.log_asset.call_args.args[0]).name,'diagnostic.json')
            self.assertTrue(all(any(k.endswith('/elapsed_seconds') for k in c.args[0]) for c in experiment.log_metrics.call_args_list))
            capture['metadata']['fp32_batchnorm']=True;torch.save(capture,capture_path)
            command[command.index('--out')+1]=str(root/'invalid-replay')
            constructor.reset_mock()
            with mock.patch.object(sys,'argv',command),mock.patch.dict('os.environ',COMET_API_KEY='synthetic',COMET_WORKSPACE='synthetic'), \
                    self.assertRaisesRegex(ValueError,'original BF16/NHWC'):
                diag.main()
            constructor.assert_not_called()


if __name__=='__main__':unittest.main()
