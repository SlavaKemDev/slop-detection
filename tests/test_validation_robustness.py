import argparse
from contextlib import ExitStack
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image
import torch

from aic.engine import ValStats, aic_from_stats
from scripts import audit_validation_robustness as audit


class BytesSource:
    def __init__(self, files):
        self.files = files

    def read(self, path):
        return self.files[path]


class TinyRoiModel(torch.nn.Module):
    num_experts = 1

    def __init__(self, coarse=False):
        super().__init__()
        self.conv = torch.nn.Conv2d(3,1,1)
        self.coarse, self.calls = coarse, []

    def forward(self, image):
        self.calls.append(image.shape[-1])
        return self.conv(image), torch.full((len(image),1),3. if self.coarse else -3.)


class ValidationRobustnessTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_only_whitelisted_rgb_reencoded_at_native_geometry_masks_and_other_bytes_exact(self):
        image = np.random.default_rng(42).integers(0,256,(17,23,3),dtype=np.uint8)
        rgb,mask = io.BytesIO(),io.BytesIO()
        Image.fromarray(image).save(rgb,format='PNG')
        Image.fromarray(np.eye(17,23,dtype=np.uint8)*255).save(mask,format='PNG')
        original = rgb.getvalue(); gt = mask.getvalue()
        source = BytesSource({'edited.png':original,'mask.png':gt,'meta.bin':b'not an image'})
        self.assertIs(audit.ValidationJpegSource(source,['edited.png'],None).read('edited.png'),original)
        encoded = []
        for quality in (90,75):
            wrapped = audit.ValidationJpegSource(source,['edited.png'],quality)
            data = wrapped.read('edited.png'); encoded.append(data)
            with Image.open(io.BytesIO(data)) as result:
                self.assertEqual((result.format,result.mode,result.size),('JPEG','RGB',(23,17)))
                self.assertFalse(np.array_equal(np.asarray(result),image))
            self.assertEqual(wrapped.read('mask.png'),gt)
            self.assertEqual(wrapped.read('meta.bin'),b'not an image')
            self.assertEqual(source.read('edited.png'),original)
        self.assertNotEqual(encoded[0],encoded[1])
        self.assertEqual(audit.REGIMES,(('original',None),('jpeg90',90),('jpeg75',75)))
        with self.assertRaises(ValueError):audit.ValidationJpegSource(source,['edited.png'],85)

    def fixture(self, root, keep_small=True, experts=1):
        val = pd.DataFrame(dict(img_path=[f'rgb{i}.png' for i in range(2353)],
            group=[f'scene{i%156}' for i in range(2353)], source=['ps']*2353,
            label=[1]*1921+[0]*432, kind=['stage2_pos']*1921+['src_neg']*432))
        stats = ValStats(np.array([.5]),np.r_[np.full(1921,.8),np.zeros(432)][:,None],
                         np.full((2353,1),.005),val.label.to_numpy(),np.full(2353,.1))
        best = {**aic_from_stats(stats,0,.9,0.,None,keep_small_masks=keep_small),
                'threshold':.5,'cls_threshold':.9,'min_area':0.}
        saved = dict(prepared_index=True,native_val=True,num_experts=experts,keep_small_masks=keep_small,
                     size=8,seed=42,channels_last=False,mask_data='separate-masks')
        checkpoint = dict(args=saved,best=best,epoch=3,ema={'selected':'synthetic EMA'},
                          model={'selected':'synthetic raw'},manifest_sha256=audit.ROI_MANIFEST_SHA256)
        parent=root/'parent';parent.mkdir()
        path=parent/'best.pth';path.write_bytes(b'synthetic placeholder; torch.load is mocked')
        index=root/'index.csv';index.write_text('metadata fixture; final_validation is mocked')
        args=argparse.Namespace(checkpoint=path,index=index,data=root/'data',out=root/'audit')
        return args,checkpoint,val,stats

    def patches(self, stack, args, checkpoint, val, stats, *, replay_bad=False, roi=False):
        experiment=mock.Mock();experiment.url='offline://robustness';experiment.get_key.return_value='offline-run'
        sdk=types.ModuleType('comet_ml');sdk.Experiment=mock.Mock(return_value=experiment)
        stack.enter_context(mock.patch.dict('sys.modules',{'comet_ml':sdk}))
        stack.enter_context(mock.patch.dict('os.environ',{'COMET_API_KEY':'offline-placeholder','COMET_WORKSPACE':'offline'}))
        stack.enter_context(mock.patch('sys.argv',['audit']+[item for key in ('checkpoint','index','data','out')
            for item in ('--'+key,str(getattr(args,key)))]))
        stack.enter_context(mock.patch.object(audit.torch,'load',return_value=checkpoint))
        validation=stack.enter_context(mock.patch.object(audit,'final_validation',return_value=val))
        stack.enter_context(mock.patch.object(audit.torch.cuda,'is_available',return_value=True))
        stack.enter_context(mock.patch.object(audit,'set_seed'))
        stack.enter_context(mock.patch.object(audit.torch.multiprocessing,'set_sharing_strategy'))
        fine,coarse=TinyRoiModel(),TinyRoiModel(True)
        build=stack.enter_context(mock.patch.object(audit,'frozen_model',return_value=fine))
        payload={'selected':'synthetic frozen A'} if roi else None
        stack.enter_context(mock.patch.object(audit,'validate_roi_bundle',return_value=payload))
        stack.enter_context(mock.patch.object(audit,'roi_enabled',return_value=roi))
        coarse_load=stack.enter_context(mock.patch.object(audit,'load_roi_coarse',return_value=coarse))
        base,masks=BytesSource({}),BytesSource({})
        stack.enter_context(mock.patch.object(audit,'make_source',side_effect=[base,masks]))
        datasets=[]
        def dataset(index,images,mask_source,config):
            datasets.append((images,mask_source,config))
            return types.SimpleNamespace(config=config)
        stack.enter_context(mock.patch.object(audit,'ManipulationDataset',side_effect=dataset))
        loader=stack.enter_context(mock.patch.object(audit,'DataLoader',side_effect=lambda ds,**kw:types.SimpleNamespace(dataset=ds)))
        def collect(model, loader, device, thresholds, *positional, **kwargs):
            self.assertIs(model,fine)
            np.testing.assert_array_equal(thresholds,[checkpoint['best']['threshold']])
            self.assertTrue(kwargs['native_masks'])
            np.testing.assert_array_equal(kwargs['kind'],val.kind.to_numpy())
            if roi:
                probability,cls=kwargs['native_predict'](model,np.zeros((17,23,3),np.uint8),'cpu',torch.bfloat16,False)
                self.assertEqual(probability.shape,(17,23))
                self.assertAlmostEqual(cls,torch.sigmoid(torch.tensor(3.)).item())
            else:self.assertNotIn('native_predict',kwargs)
            return stats
        collect_mock=stack.enter_context(mock.patch.object(audit,'collect_val_stats',side_effect=collect))
        if replay_bad:checkpoint['best']['aic']-=.01
        original_open=Path.open
        def checked_open(path,*positional,**kwargs):
            if path.name=='.env':raise AssertionError('No .env access')
            return original_open(path,*positional,**kwargs)
        stack.enter_context(mock.patch.object(Path,'open',checked_open))
        return locals()

    def test_fixed_gates_small_mask_flag_exports_and_mocked_comet_without_auth(self):
        for keep_small in (False,True):
            with self.subTest(keep_small=keep_small),tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
                args,checkpoint,val,stats=self.fixture(Path(temporary),keep_small,experts=2)
                p=self.patches(stack,args,checkpoint,val,stats)
                audit.main()
                self.assertEqual(p['collect_mock'].call_count,3)
                self.assertEqual([item[0].quality for item in p['datasets']],[None,90,75])
                self.assertTrue(all(item[1] is p['masks'] and item[2].train is False for item in p['datasets']))
                p['build'].assert_called_once_with(checkpoint,checkpoint['ema'],'cuda')
                p['coarse_load'].assert_not_called()
                report=json.loads((args.out/'summary.json').read_text())
                self.assertTrue(report['original_replay_pass'])
                self.assertEqual([row['jpeg_quality'] for row in report['results']],[None,90,75])
                self.assertFalse(report['thresholds_tuned']);self.assertFalse(report['test_accessed'])
                for name,_ in audit.REGIMES:
                    with np.load(args.out/(name+'.npz'),allow_pickle=False) as arrays:
                        np.testing.assert_array_equal(arrays['label'],val.label)
                        np.testing.assert_array_equal(arrays['group'],val.group)
                        np.testing.assert_array_equal(arrays['img_path'],val.img_path)
                        np.testing.assert_array_equal(arrays['area'],stats.area)
                        np.testing.assert_array_equal(arrays['gated_area'],.005 if keep_small else 0.)
                p['experiment'].end.assert_called_once()
                options=p['sdk'].Experiment.call_args.kwargs
                for name in ('auto_metric_logging','auto_param_logging','auto_output_logging','log_code',
                             'log_env_details','log_env_host','log_env_gpu','log_env_cpu','log_git_metadata','log_git_patch'):
                    self.assertIs(options[name],False)
                self.assertNotIn('api_key',options)

    def test_original_replay_mismatch_aborts_before_any_jpeg_regime(self):
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            args,checkpoint,val,stats=self.fixture(Path(temporary))
            p=self.patches(stack,args,checkpoint,val,stats,replay_bad=True)
            with self.assertRaisesRegex(ValueError,'JPEG stress audit aborted'):audit.main()
            self.assertEqual(p['collect_mock'].call_count,1)
            self.assertEqual([item[0].quality for item in p['datasets']],[None])
            self.assertTrue((args.out/'original.npz').exists())
            self.assertFalse((args.out/'jpeg90.npz').exists())
            self.assertFalse(json.loads((args.out/'summary.json').read_text())['original_replay_pass'])
            p['experiment'].end.assert_called_once()

    def test_dual_roi_reuses_one_frozen_a_and_exact_two_calls_with_a_global_class(self):
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            args,checkpoint,val,stats=self.fixture(Path(temporary))
            p=self.patches(stack,args,checkpoint,val,stats,roi=True)
            audit.main()
            p['coarse_load'].assert_called_once_with(p['payload'],'cuda')
            self.assertEqual(p['coarse'].calls,[448]*3)
            self.assertEqual(p['fine'].calls,[384]*3)

    def test_expert_thresholds_rejected_and_frozen_model_fallback_supported(self):
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            args,checkpoint,val,stats=self.fixture(Path(temporary))
            checkpoint['best']['threshold_expert0']=.5
            p=self.patches(stack,args,checkpoint,val,stats)
            with self.assertRaisesRegex(ValueError,'one saved mask threshold'):audit.main()
            p['build'].assert_not_called();p['sdk'].Experiment.assert_not_called()
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            args,checkpoint,val,stats=self.fixture(Path(temporary))
            checkpoint['ema']=None
            p=self.patches(stack,args,checkpoint,val,stats)
            audit.main()
            p['build'].assert_called_once_with(checkpoint,checkpoint['model'],'cuda')
            self.assertEqual(json.loads((args.out/'summary.json').read_text())['source_state'],'model')


if __name__=='__main__':unittest.main()
