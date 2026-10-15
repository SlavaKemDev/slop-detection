import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

from aic import train
from aic.engine import ValStats


class TinyModel(torch.nn.Module):
    num_experts = 1
    encoder_normalization = False
    forensic_fusion = False

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.3))


class TrainingSmallMaskSelectionTest(unittest.TestCase):
    def fixture(self, root):
        rows=[]
        for i in range(4):
            positive=i%2==0;stage='stage1' if i<2 else 'stage2'
            rows.append(dict(img_path=f'train{i}.png',mask_path=f'train{i}_mask.png' if positive else '',
                label=int(positive),group=f'train{i}',split='train',stage=stage,recompress=0,source='stage1' if i<2 else 'ps',
                kind='stage1_neg' if not positive and i<2 else ('src_neg' if not positive else stage+'_pos'),area_frac=.005 if positive else 0.))
        for i,(stage,source,label,area) in enumerate([('stage1','stage1',1,.005),('stage1','stage1',0,0.),
                ('stage2','ps',1,.005),('stage2','flux1dev',1,.03),('stage2','flux1filldev',1,.06),('stage2','src',0,0.)]):
            rows.append(dict(img_path=f'val{i}.png',mask_path=f'val{i}_mask.png' if label else '',label=label,
                group=f'val{i}',split='val',stage=stage,recompress=0,source=source,
                kind='stage1_neg' if stage=='stage1' and not label else ('src_neg' if not label else stage+'_pos'),area_frac=area))
        index=root/'index.csv';pd.DataFrame(rows).to_csv(index,index=False)
        args=['train','--data',str(root),'--index',str(index),'--prepared-index','--native-val',
              '--encoder-weights','none','--size','8','--epochs','2','--batch-size','2','--epoch-samples','2',
              '--num-workers','0','--ema-decay','0']
        return args,index

    def stats(self, thresholds, epoch):
        label=np.array([1,0,1,1,1,0],dtype=float)
        dice=np.outer(label,np.full(len(thresholds),.55 if epoch==1 else .95))
        area=np.tile(np.full(6,.02) if epoch==1 else [.005,.02,.005,.005,.01,.02],(len(thresholds),1)).T
        cls=np.array([1.,.8,1.,1.,1.,.8]) if epoch==1 else np.full(6,.1)
        if epoch!=1:cls[[1,5]]=.8
        return ValStats(np.asarray(thresholds),dice,area,label,cls,
                        kind=np.array(['stage1_pos','stage1_neg','stage2_pos','stage2_pos','stage2_pos','src_neg']))

    def run_train(self, args):
        def collect(model, loader, device, thresholds, *positional, **kwargs):
            if kwargs.get('desc')=='initial transfer':
                self.assertEqual(thresholds.tolist(),[.5])
                return self.stats(thresholds,2)
            expected=np.round(np.arange(.05,.96,.05),3)
            if '--keep-small-masks' in args:expected=np.unique(np.r_[expected,.975,.99,.995,.999])
            np.testing.assert_array_equal(thresholds,expected)
            return self.stats(thresholds,training.call_count)
        with mock.patch.object(sys,'argv',args),mock.patch.object(train.torch.cuda,'is_available',return_value=False), \
                mock.patch.object(train,'build_model',side_effect=lambda **kwargs:TinyModel()), \
                mock.patch.object(train,'train_one_epoch',return_value={'total':1.}) as training, \
                mock.patch.object(train,'collect_val_stats',side_effect=collect),contextlib.redirect_stdout(io.StringIO()):
            train.main()
        return training.call_count

    def test_flag_selects_deployment_epoch_and_source_tiny_metrics_preserve_strict_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);args,_=self.fixture(root)
            with mock.patch.object(sys,'argv',args):self.assertIs(train.parse_args().keep_small_masks,False)
            for keep in (False,True):
                out=root/('smallmask' if keep else 'legacy')
                self.assertEqual(self.run_train(args+['--out',str(out)]+(['--keep-small-masks'] if keep else [])),2)
                best=torch.load(out/'best.pth',weights_only=False)
                self.assertEqual(best['epoch'],2 if keep else 1)
                self.assertIs(best['args']['keep_small_masks'],keep)
                if keep:
                    point=best['best'];self.assertEqual(point['min_area'],0.)
                    self.assertAlmostEqual(point['dice_pos'],2*.95/3)
                    self.assertEqual(point['dice_ps'],.95);self.assertEqual(point['dice_flux1dev'],.95)
                    self.assertEqual(point['dice_flux1filldev'],0.)  # Exactly1% candidate remains class-gated.
                    self.assertEqual(point['dice_stage1'],.95)
                    self.assertEqual(point['dice_lt1pct'],.95);self.assertEqual(point['dice_1to5pct'],.95)
                    self.assertEqual(point['dice_ge5pct'],0.);self.assertEqual(point['fpr_stage1_neg'],0.)
                else:self.assertAlmostEqual(best['best']['dice_pos'],.55)

    def test_new_child_replays_parent_legacy_gate_before_deployment_epoch_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);args,index=self.fixture(root)
            with mock.patch.object(sys,'argv',args):saved=vars(train.parse_args())
            saved.pop('keep_small_masks')  # Legacy parent missing flag means False.
            parent=root/'parent.pth';model=TinyModel()
            torch.save(dict(args=saved,epoch=1,model=model.state_dict(),ema=model.state_dict(),
                manifest_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
                best=dict(aic=0.,threshold=.5,cls_threshold=.9,min_area=0.)),parent)
            out=root/'warm';before=parent.read_bytes()
            self.run_train(args+['--out',str(out),'--keep-small-masks','--init-from',str(parent),'--init-from-ema'])
            initial=json.loads((out/'initial.json').read_text())
            self.assertEqual(initial['aic_delta'],0.);self.assertEqual(initial['dice_pos'],0.)
            best=torch.load(out/'best.pth',weights_only=False)
            self.assertEqual(best['epoch'],2);self.assertIs(best['args']['keep_small_masks'],True)
            self.assertEqual(parent.read_bytes(),before)

    def test_full_native_scope_and_resume_policy_cannot_change(self):
        for invalid in (['--limit-train','1'],['--limit-val','1'],['--roi-warm-start'],['--native-crop']):
            command=['train','--data','unused','--index','unused','--prepared-index','--native-val','--keep-small-masks']+invalid
            with self.subTest(invalid=invalid),mock.patch.object(sys,'argv',command), \
                    mock.patch.object(train,'build_model') as build,self.assertRaisesRegex(ValueError,'requires full prepared/native'):
                train.main()
            build.assert_not_called()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);args,_=self.fixture(root)
            for saved_flag in (False,True):
                out=root/str(saved_flag)
                self.run_train(args+['--out',str(out)]+(['--keep-small-masks'] if saved_flag else []))
                with self.subTest(saved_flag=saved_flag),self.assertRaisesRegex(ValueError,'different keep_small_masks'):
                    self.run_train(args+['--out',str(root/('wrong-'+str(saved_flag))),'--resume',str(out/'last.pth')]
                                   +([] if saved_flag else ['--keep-small-masks']))


if __name__=='__main__':unittest.main()
