import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
NAMES=('maxvit-448-roi-coarse','maxvit-384-roi-native-fine')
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
 saved=dict(encoder='tu-maxvit_tiny_tf_512.in1k',encoder_weights='imagenet',decoder='unet',size=size,epochs=6,num_experts=1,
   no_forensic_stem=False,encoder_normalization=True,forensic_fusion=True,positive_only_dice=True,
   native_crop='--native-crop' in args,decoder_channels=[64,32,16,8,8],prepared_index=True,native_val=True)
 checkpoint=dict(args=saved,epoch=4,model={'x':torch.zeros(1)},ema={'x':torch.ones(1)},
   manifest_sha256='''+repr(FIXED)+''',best=dict(aic=.7,threshold=.95,cls_threshold=0.,min_area=0.))
 if size==384:
  source=Path(value('--roi-coarse-checkpoint'))
  digest=hashlib.sha256(source.read_bytes()).hexdigest()
  checkpoint['roi_coarse']={'source_checkpoint_sha256':digest if not os.environ.get('WRONG_COARSE_SHA') else '0'*64}
  saved['roi_policy']={'type':'synthetic bundle fixture; real helper tested separately'}
 torch.save(checkpoint,output/'best.pth')
 epochs=5 if ((os.environ.get('INCOMPLETE_A') and size==448) or (os.environ.get('INCOMPLETE_B') and size==384)) else 6
 (output/'history.json').write_text(json.dumps([dict(epoch=i,aic=.7 if i==4 else .6) for i in range(1,epochs+1)]))
else:
 output,name=Path(args[0]),args[1]
 sequence.append({'step':'prepare','name':name});events.write_text(json.dumps(sequence))
 if os.environ.get('FAIL_PREPARE')==name:sys.exit(41)
 sub=Path(os.environ['FINAL_SUBMISSION_DIR'])/name;sub.parent.mkdir(exist_ok=True);sub.mkdir()
 for suffix in ('.zip','.validation.json','.zip.comet.json','.predict.log','.comet.log'):
  Path(str(sub)+suffix).write_text('synthetic submission; no inference or RGB')
 if os.environ.get('MUTATE_A') and name==''' +repr(NAMES[0])+''':
  checkpoint=output/'best.pth';checkpoint.write_bytes(checkpoint.read_bytes()+b'changed')
''')
        data=root/'data';data.mkdir();(data/'index.csv').write_bytes(b'fixture-manifest\n')
        return {**os.environ,'FINAL_DATA_DIR':str(data),'FINAL_RUN_DIR':str(root/'runs'),
            'FINAL_SUBMISSION_DIR':str(root/'submissions'),'EVENTS_FILE':str(root/'events.json'),
            'PATH':str(binary)+os.pathsep+os.environ['PATH'],'PYTHONPATH':str(PROJECT),'NO_ALBUMENTATIONS_UPDATE':'1'}

    def launch(self,root,env):
        return subprocess.run(['bash','scripts/train_final_native_roi.sh'],cwd=root,env=env,
                              capture_output=True,text=True,timeout=60)

    def test_fixed_cold_recipe_order_complete_bundle_and_one_zip_per_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);env=self.fixture(root);result=self.launch(root,env)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            events=json.loads((root/'events.json').read_text())
            self.assertEqual([(e['step'],e['name']) for e in events],[(s,n) for n in NAMES for s in ('train','prepare')])
            for event,size in zip((events[0],events[2]),('448','384')):
                args=event['args'];self.assertEqual(event['offline'],'1')
                expected={'--size':size,'--epochs':'6','--epoch-samples':'16000','--batch-size':'8','--num-workers':'6',
                    '--lr':'0.0002','--encoder-lr-scale':'0.2','--ema-decay':'0.99','--neg-fraction':'0.3',
                    '--stage2-fraction':'0.75','--encoder-weights':'imagenet','--stage2-aug-preset':'lightfreq','--num-experts':'1'}
                for key,value in expected.items():self.assertEqual(args[args.index(key)+1],value)
                for key in ('--native-val','--prepared-index','--encoder-normalization','--forensic-fusion','--positive-only-dice'):
                    self.assertIn(key,args)
                for key in ('--init-from','--resume','--v5-core-loss'):self.assertNotIn(key,args)
            self.assertNotIn('--native-crop',events[0]['args'])
            self.assertIn('--native-crop',events[2]['args'])
            args=events[2]['args']
            self.assertEqual(args[args.index('--roi-coarse-checkpoint')+1],str(root/'runs'/NAMES[0]/'best.pth'))
            for name in NAMES:
                for suffix in SUFFIXES:self.assertTrue((root/'submissions'/(name+suffix)).exists())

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


if __name__=='__main__':unittest.main()
