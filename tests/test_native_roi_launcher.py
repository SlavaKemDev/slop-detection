import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT=Path(__file__).resolve().parents[1]
NAMES=('maxvit-448-roi-coarse','maxvit-384-roi-native-fine')
PARENT='maxvit-576-fusion-posdice'
FIXED='2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329'
SUFFIXES=('', '.zip', '.validation.json', '.zip.comet.json', '.predict.log', '.comet.log')


class NativeRoiLauncherTest(unittest.TestCase):
    def fixture(self,root):
        scripts,binary=root/'scripts',root/'bin'
        scripts.mkdir();binary.mkdir()
        shutil.copyfile(PROJECT/'scripts/train_final_native_roi.sh',scripts/'train_final_native_roi.sh')
        (scripts/'guard.py').write_text(
            'import hashlib,sys,types\nimport aic.roi as roi\n'
            'roi.validate_roi_bundle=lambda checkpoint:checkpoint.get("roi_coarse")\n'
            'roi._validate_training_recipe=lambda args,initialization:None\n'
            'original=hashlib.sha256\n'
            f"hashlib.sha256=lambda data=b'',*a,**k:types.SimpleNamespace(hexdigest=lambda:'{FIXED}') "
            "if data==b'fixture-manifest\\n' else original(data,*a,**k)\n"
            "sys.argv=sys.argv[1:]\nexec(compile(sys.stdin.read(),'launcher_inline','exec'))\n")
        (binary/'python').write_text('#!/usr/bin/env bash\nexec '+shlex.quote(sys.executable)+' '
            +shlex.quote(str(scripts/'guard.py'))+' "$@"\n')
        (binary/'python').chmod(0o755)
        for script,mode in (('run_comet.sh','train'),('prepare_final_submission.sh','prepare')):
            (scripts/script).write_text('#!/usr/bin/env bash\nexec '+shlex.quote(sys.executable)
                +' "$(dirname "$0")/fixture.py" '+mode+' "$@"\n')
        (scripts/'fixture.py').write_text('''import hashlib,json,os,sys
from pathlib import Path
import torch
mode,*args=sys.argv[1:]
events=Path(os.environ['EVENTS_FILE'])
sequence=json.loads(events.read_text()) if events.exists() else []
if mode=='train':
 def value(key):return args[args.index(key)+1]
 name=value('--comet-name');output=Path(value('--out'));size=int(value('--size'))
 sequence.append({'step':'train','name':name,'args':args,'offline':os.environ.get('HF_HUB_OFFLINE')})
 events.write_text(json.dumps(sequence))
 if os.environ.get('FAIL_TRAIN')==name:sys.exit(37)
 output.mkdir(parents=True)
 parent=Path(value('--init-from'))
 digest=hashlib.sha256(parent.read_bytes()).hexdigest()
 initialization=dict(recipe='maxvit576_ema_to_roi',parent_epoch=12,parent_epochs=16,source_state='ema',
   source_size=576,target_size=size,resized_bias_tables=22,manifest_sha256='''+repr(FIXED)+''',
   parent_checkpoint_sha256=digest if os.environ.get('WRONG_INIT_SHA')!=name else '0'*64)
 saved=dict(encoder='tu-maxvit_tiny_tf_512.in1k',encoder_weights='none',decoder='unet',size=size,epochs=6,num_experts=1,
   no_forensic_stem=False,encoder_normalization=True,forensic_fusion=True,positive_only_dice=True,
   native_crop='--native-crop' in args,roi_warm_start=True,init_from=str(parent),init_from_ema=True,
   decoder_channels=[64,32,16,8,8],prepared_index=True,native_val=True)
 checkpoint=dict(args=saved,epoch=4,model={'x':torch.zeros(1)},ema={'x':torch.ones(1)},
   initialization=initialization,manifest_sha256='''+repr(FIXED)+''',best=dict(aic=.7,threshold=.95,cls_threshold=0.,min_area=0.))
 if size==384:
  source=Path(value('--roi-coarse-checkpoint'))
  digest=hashlib.sha256(source.read_bytes()).hexdigest()
  checkpoint['roi_coarse']={'source_checkpoint_sha256':digest if not os.environ.get('WRONG_COARSE_SHA') else '0'*64}
  saved['roi_policy']={'type':'synthetic bundle fixture; real helper tested separately'}
 torch.save(checkpoint,output/'best.pth')
 (output/'initial.json').write_text(json.dumps(initialization))
 epochs=5 if ((os.environ.get('INCOMPLETE_A') and size==448) or (os.environ.get('INCOMPLETE_B') and size==384)) else 6
 (output/'history.json').write_text(json.dumps([dict(epoch=i,aic=.7 if i==4 else .6) for i in range(1,epochs+1)]))
 if os.environ.get('MUTATE_P_TRAIN')==name:parent.write_bytes(parent.read_bytes()+b'changed during training')
else:
 output,name=Path(args[0]),args[1]
 sequence.append({'step':'prepare','name':name});events.write_text(json.dumps(sequence))
 if os.environ.get('FAIL_PREPARE')==name:sys.exit(41)
 sub=Path(os.environ['FINAL_SUBMISSION_DIR'])/name;sub.parent.mkdir(exist_ok=True);sub.mkdir()
 for suffix in ('.zip','.validation.json','.zip.comet.json','.predict.log','.comet.log'):
  Path(str(sub)+suffix).write_text('synthetic submission; no inference or RGB')
 if os.environ.get('MUTATE_A') and name==''' +repr(NAMES[0])+''':
  checkpoint=output/'best.pth';checkpoint.write_bytes(checkpoint.read_bytes()+b'changed')
 if os.environ.get('MUTATE_P_PREPARE')==name:
  parent=Path(os.environ['FINAL_RUN_DIR'])/'''+repr(PARENT)+'''/'best.pth'
  parent.write_bytes(parent.read_bytes()+b'changed during prepare')
''')
        data=root/'data';data.mkdir();(data/'index.csv').write_bytes(b'fixture-manifest\n')
        parent=root/'runs'/PARENT;parent.mkdir(parents=True)
        saved=dict(encoder='tu-maxvit_tiny_tf_512.in1k',encoder_weights='imagenet',decoder='unet',size=576,epochs=16,
            num_experts=1,no_forensic_stem=False,encoder_normalization=True,forensic_fusion=True,
            positive_only_dice=True,decoder_channels=[64,32,16,8,8],prepared_index=True,native_val=True)
        torch.save(dict(args=saved,epoch=12,model={'x':torch.zeros(1)},ema={'x':torch.ones(1)},
            manifest_sha256=FIXED,best=dict(aic=.8,threshold=.95,cls_threshold=0.,min_area=0.)),parent/'best.pth')
        (parent/'history.json').write_text(json.dumps([dict(epoch=i,aic=.8 if i==12 else .6) for i in range(1,17)]))
        return {**os.environ,'FINAL_DATA_DIR':str(data),'FINAL_RUN_DIR':str(root/'runs'),
            'FINAL_SUBMISSION_DIR':str(root/'submissions'),'EVENTS_FILE':str(root/'events.json'),
            'PATH':str(binary)+os.pathsep+os.environ['PATH'],'PYTHONPATH':str(PROJECT),'NO_ALBUMENTATIONS_UPDATE':'1'}

    def launch(self,root,env):
        return subprocess.run(['bash','scripts/train_final_native_roi.sh'],cwd=root,env=env,
                              capture_output=True,text=True,timeout=60)

    def test_fixed_warm_recipe_same_parent_order_complete_bundle_and_one_zip_per_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);env=self.fixture(root)
            parent=root/'runs'/PARENT/'best.pth';parent_bytes=parent.read_bytes()
            parent_sha=hashlib.sha256(parent_bytes).hexdigest()
            result=self.launch(root,env)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            events=json.loads((root/'events.json').read_text())
            self.assertEqual([(e['step'],e['name']) for e in events],[(s,n) for n in NAMES for s in ('train','prepare')])
            for event,size in zip((events[0],events[2]),('448','384')):
                args=event['args'];self.assertEqual(event['offline'],'1')
                expected={'--size':size,'--epochs':'6','--epoch-samples':'16000','--batch-size':'8','--num-workers':'6',
                    '--lr':'0.00003','--encoder-lr-scale':'1','--ema-decay':'0.99','--neg-fraction':'0.3',
                    '--stage2-fraction':'0.75','--encoder-weights':'none','--stage2-aug-preset':'lightfreq','--num-experts':'1',
                    '--init-from':str(parent)}
                for key,value in expected.items():self.assertEqual(args[args.index(key)+1],value)
                for key in ('--native-val','--prepared-index','--encoder-normalization','--forensic-fusion','--positive-only-dice',
                            '--roi-warm-start','--init-from-ema'):
                    self.assertIn(key,args)
                for key in ('--resume','--v5-core-loss'):self.assertNotIn(key,args)
            self.assertNotIn('--native-crop',events[0]['args'])
            self.assertIn('--native-crop',events[2]['args'])
            args=events[2]['args']
            self.assertEqual(args[args.index('--roi-coarse-checkpoint')+1],str(root/'runs'/NAMES[0]/'best.pth'))
            for name in NAMES:
                for suffix in SUFFIXES:self.assertTrue((root/'submissions'/(name+suffix)).exists())
                initialization=json.loads((root/'runs'/name/'initial.json').read_text())
                self.assertEqual(initialization['parent_checkpoint_sha256'],parent_sha)
                self.assertEqual(initialization['source_state'],'ema')
                self.assertEqual(initialization['resized_bias_tables'],22)
            self.assertEqual(parent.read_bytes(),parent_bytes)

    def test_all_outputs_and_submission_sidecars_are_protected_before_training(self):
        for name in NAMES:
            for suffix in ('run',)+SUFFIXES:
                with self.subTest(name=name,suffix=suffix),tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary);env=self.fixture(root)
                    p=(root/'runs'/name) if suffix=='run' else (root/'submissions'/(name+suffix))
                    p.parent.mkdir(parents=True,exist_ok=True)
                    if suffix in ('run',''):p.mkdir()
                    else:p.write_text('preserve existing artifact')
                    result=self.launch(root,env)
                    self.assertNotEqual(result.returncode,0)
                    self.assertIn('Preserve',result.stderr)
                    self.assertFalse((root/'events.json').exists())

    def test_incomplete_or_mutated_coarse_and_training_or_prepare_failure_stop_fine(self):
        for flag,value in (('INCOMPLETE_A','1'),('MUTATE_A','1'),('FAIL_TRAIN',NAMES[0]),('FAIL_PREPARE',NAMES[0])):
            with self.subTest(flag=flag),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);env=self.fixture(root);result=self.launch(root,{**env,flag:value})
                self.assertNotEqual(result.returncode,0)
                events=json.loads((root/'events.json').read_text())
                self.assertFalse(any(e['name']==NAMES[1] for e in events))

    def test_fine_cannot_export_a_different_coarse_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);env=self.fixture(root);result=self.launch(root,{**env,'WRONG_COARSE_SHA':'1'})
            self.assertNotEqual(result.returncode,0)
            self.assertIn('same frozen coarse',result.stderr)
            events=json.loads((root/'events.json').read_text())
            self.assertEqual([(e['step'],e['name']) for e in events],
                [('train',NAMES[0]),('prepare',NAMES[0]),('train',NAMES[1])])

    def test_fine_incomplete_history_cannot_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);env=self.fixture(root);result=self.launch(root,{**env,'INCOMPLETE_B':'1'})
            self.assertNotEqual(result.returncode,0)
            self.assertIn('completed six-epoch',result.stderr)
            events=json.loads((root/'events.json').read_text())
            self.assertEqual([(e['step'],e['name']) for e in events],
                [('train',NAMES[0]),('prepare',NAMES[0]),('train',NAMES[1])])

    def test_incomplete_parent_stops_before_any_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);env=self.fixture(root)
            history=root/'runs'/PARENT/'history.json'
            history.write_text(json.dumps(json.loads(history.read_text())[:-1]))
            result=self.launch(root,env)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('incomplete',result.stderr)
            self.assertFalse((root/'events.json').exists())

    def test_wrong_initializer_sha_stops_each_run_before_its_submission(self):
        for name in NAMES:
            with self.subTest(name=name),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);env=self.fixture(root);result=self.launch(root,{**env,'WRONG_INIT_SHA':name})
                self.assertNotEqual(result.returncode,0)
                self.assertIn('same frozen MaxViT576 initializer',result.stderr)
                events=json.loads((root/'events.json').read_text())
                expected=[('train',NAMES[0])]
                if name==NAMES[1]:expected += [('prepare',NAMES[0]),('train',NAMES[1])]
                self.assertEqual([(e['step'],e['name']) for e in events],expected)

    def test_parent_mutation_during_either_training_or_coarse_prepare_stops(self):
        for flag,name in (('MUTATE_P_TRAIN',NAMES[0]),('MUTATE_P_TRAIN',NAMES[1]),('MUTATE_P_PREPARE',NAMES[0])):
            with self.subTest(flag=flag,name=name),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);env=self.fixture(root);result=self.launch(root,{**env,flag:name})
                self.assertNotEqual(result.returncode,0)
                self.assertIn('MaxViT576',result.stderr)
                events=json.loads((root/'events.json').read_text())
                expected=[('train',NAMES[0])]
                if flag=='MUTATE_P_PREPARE' or name==NAMES[1]:expected.append(('prepare',NAMES[0]))
                if name==NAMES[1]:expected.append(('train',NAMES[1]))
                self.assertEqual([(e['step'],e['name']) for e in events],expected)
                if len(expected)>1:self.assertTrue((root/'submissions'/(NAMES[0]+'.zip')).exists())


if __name__=='__main__':unittest.main()
