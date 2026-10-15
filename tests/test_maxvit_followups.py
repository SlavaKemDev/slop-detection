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

PROJECT = Path(__file__).resolve().parents[1]
FIXED = '2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329'
NAMES = ('maxvit-576-fusion-posdice-warm-v5-core', 'maxvit-576-fusion-posdice-warm-control',
         'maxvit-576-fusion-posdice-warm-moe')


class MaxvitFollowupsTest(unittest.TestCase):
    def fixture(self, root):
        scripts, binary = root / 'scripts', root / 'bin'
        scripts.mkdir()
        binary.mkdir()
        shutil.copyfile(PROJECT / 'scripts/train_final_maxvit_followups.sh', scripts / 'train_final_maxvit_followups.sh')
        # Real inline guards execute, with only a tiny synthetic manifest's SHA mocked.
        (scripts / 'guard.py').write_text(
            'import hashlib,sys,types\noriginal=hashlib.sha256\n'
            f"hashlib.sha256=lambda data=b'',*a,**k: types.SimpleNamespace(hexdigest=lambda:'{FIXED}') "
            "if data==b'fixture-manifest\\n' else original(data,*a,**k)\n"
            "sys.argv=sys.argv[1:]\nexec(compile(sys.stdin.read(),'launcher_inline','exec'))\n")
        (binary / 'python').write_text('#!/usr/bin/env bash\nexec ' + shlex.quote(sys.executable)
            + ' ' + shlex.quote(str(scripts / 'guard.py')) + ' "$@"\n')
        (binary / 'python').chmod(0o755)
        (scripts / 'run_comet.sh').write_text('#!/usr/bin/env bash\nexec ' + shlex.quote(sys.executable)
            + ' "$(dirname "$0")/capture.py" "$@"\n')
        (scripts / 'capture.py').write_text(
            'import hashlib,json,os,sys\nfrom pathlib import Path\n'
            'args=sys.argv[1:]\nlog=Path(os.environ["CALLS_FILE"])\n'
            'calls=json.loads(log.read_text()) if log.exists() else []\n'
            'calls.append(args)\nlog.write_text(json.dumps(calls))\n'
            'events=Path(os.environ["EVENTS_FILE"])\nsequence=json.loads(events.read_text()) if events.exists() else []\n'
            'sequence.append("train:"+args[args.index("--comet-name")+1])\nevents.write_text(json.dumps(sequence))\n'
            'if os.environ.get("FAIL_RUN_NAME")==args[args.index("--comet-name")+1]:sys.exit(37)\n'
            'parent=Path(args[args.index("--init-from")+1])\n'
            'out=Path(args[args.index("--out")+1])\nout.mkdir(parents=True)\n'
            '(out/"initial.json").write_text(json.dumps(dict(parent_checkpoint_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),source_state="ema",parent_epoch=14)))\n'
            '(out/"history.json").write_text(json.dumps([dict(epoch=i) for i in range(1,7)]))\n'
            'if os.environ.get("MUTATE_PARENT")=="1":parent.write_bytes(parent.read_bytes()+b"changed")\n')
        (scripts / 'prepare_final_submission.sh').write_text('#!/usr/bin/env bash\nexec ' + shlex.quote(sys.executable)
            + ' "$(dirname "$0")/prepare.py" "$@"\n')
        (scripts / 'prepare.py').write_text(
            'import json,os,sys\nfrom pathlib import Path\n'
            'run,name=Path(sys.argv[1]),sys.argv[2]\n'
            'assert [r["epoch"] for r in json.loads((run/"history.json").read_text())]==list(range(1,7))\n'
            'events=Path(os.environ["EVENTS_FILE"])\nsequence=json.loads(events.read_text())\n'
            'sequence.append("prepare:"+name)\nevents.write_text(json.dumps(sequence))\n'
            'if os.environ.get("FAIL_PREPARE_NAME")==name:sys.exit(41)\n'
            'output=Path(os.environ["FINAL_SUBMISSION_DIR"])/name\noutput.parent.mkdir(exist_ok=True)\noutput.mkdir()\n'
            'for suffix in (".zip",".validation.json",".zip.comet.json",".predict.log",".comet.log"):\n'
            ' Path(str(output)+suffix).write_text("synthetic submission fixture; no RGB/inference")\n')
        data, runs = root / 'data', root / 'runs'
        data.mkdir()
        (data / 'index.csv').write_bytes(b'fixture-manifest\n')
        parent = runs / 'maxvit-576-fusion-posdice/best.pth'
        parent.parent.mkdir(parents=True)
        checkpoint = dict(epoch=14, args=dict(encoder='tu-maxvit_tiny_tf_512.in1k', decoder='unet', size=576,
            epochs=16, no_forensic_stem=False, encoder_normalization=True, forensic_fusion=True,
            positive_only_dice=True, num_experts=1, decoder_channels=[64,32,16,8,8],
            prepared_index=True, native_val=True), manifest_sha256=FIXED,
            best=dict(aic=.7, threshold=.95, cls_threshold=0., min_area=0.),
            model={'x':torch.tensor([0.])}, ema={'x':torch.tensor([1.])})
        torch.save(checkpoint, parent)
        (parent.parent / 'history.json').write_text(json.dumps([dict(epoch=i, aic=.7 if i==14 else .6) for i in range(1,17)]))
        # The focus launcher pins the real parent bytes; substitute only this tiny fixture's SHA.
        (scripts / 'train_final_maxvit_stage2_focus.sh').write_text(
            (PROJECT / 'scripts/train_final_maxvit_stage2_focus.sh').read_text().replace(
                'eec0137d859d7ffc301a9fc9c2d079e7811b882df07c4ec59a2ecbaec72db9e3',
                hashlib.sha256(parent.read_bytes()).hexdigest()))
        environment = {**os.environ, 'FINAL_DATA_DIR':str(data), 'FINAL_RUN_DIR':str(runs),
            'CALLS_FILE':str(root/'calls.json'), 'PATH':str(binary)+os.pathsep+os.environ['PATH'],
            'EVENTS_FILE':str(root/'events.json'), 'FINAL_SUBMISSION_DIR':str(root/'submissions'),
            'PYTHONPATH':str(PROJECT), 'NO_ALBUMENTATIONS_UPDATE':'1'}
        return environment, parent

    def launch(self, root, environment):
        return subprocess.run(['bash','scripts/train_final_maxvit_followups.sh'], cwd=root,
            env=environment, capture_output=True, text=True, timeout=40)

    def test_three_runs_have_same_parent_and_control_is_shared_by_loss_and_moe_comparisons(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            environment,parent=self.fixture(root)
            digest=hashlib.sha256(parent.read_bytes()).hexdigest()
            result=self.launch(root,environment)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            variant,control,moe=json.loads((root/'calls.json').read_text())
            self.assertNotIn('--v5-core-loss',control)
            self.assertIn('--v5-core-loss',variant)
            self.assertNotIn('--v5-core-loss',moe)
            self.assertNotIn('--router-weight',moe)  # Existing RGB-family training default.
            def shared(args, without_experts=False):
                args=args.copy()
                for key in ('--out','--comet-name') + (('--num-experts',) if without_experts else ()):
                    i=args.index(key);del args[i:i+2]
                if '--v5-core-loss' in args:args.remove('--v5-core-loss')
                return args
            self.assertEqual(shared(control),shared(variant))
            self.assertEqual(shared(control,True),shared(moe,True))
            expected={'--epochs':'6','--epoch-samples':'16000','--lr':'0.00003','--encoder-lr-scale':'1',
                '--ema-decay':'0.99','--batch-size':'8','--num-workers':'6','--size':'576',
                '--stage2-fraction':'0.75','--neg-fraction':'0.3','--stage2-aug-preset':'lightfreq',
                '--aug-preset':'base','--encoder-weights':'none'}
            for args,name in zip((variant,control,moe),NAMES):
                for key,value in expected.items():self.assertEqual(args[args.index(key)+1],value)
                self.assertEqual(args[args.index('--num-experts')+1], '2' if name==NAMES[2] else '1')
                for key in ('--init-from-ema','--positive-only-dice','--forensic-fusion','--encoder-normalization','--native-val','--prepared-index'):
                    self.assertIn(key,args)
                self.assertEqual(args[args.index('--init-from')+1],str(parent))
                self.assertEqual(args[args.index('--comet-name')+1],name)
                self.assertEqual(json.loads((root/'runs'/name/'initial.json').read_text())['parent_checkpoint_sha256'],digest)
            self.assertEqual(hashlib.sha256(parent.read_bytes()).hexdigest(),digest)
            self.assertEqual(json.loads((root/'events.json').read_text()),
                [action+':'+name for name in NAMES for action in ('train','prepare')])
            for name in NAMES:
                for suffix in ('','.zip','.validation.json','.zip.comet.json','.predict.log','.comet.log'):
                    self.assertTrue((root/'submissions'/(name+suffix)).exists())
            self.assertNotEqual(self.launch(root,environment).returncode,0)
            self.assertEqual(len(json.loads((root/'calls.json').read_text())),3)

    def test_any_existing_output_prevents_all_three_runs(self):
        for name in NAMES:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);environment,_=self.fixture(root)
                (root/'runs'/name).mkdir()
                result=self.launch(root,environment)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('Preserve all',result.stderr)
                self.assertFalse((root/'calls.json').exists())

    def test_incomplete_parent_wrong_manifest_or_nonema_prevents_training(self):
        for bad in ('incomplete','manifest','noema'):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);environment,parent=self.fixture(root)
                if bad=='incomplete':
                    (parent.parent/'history.json').write_text(json.dumps([dict(epoch=1,aic=.7)]))
                elif bad=='manifest':
                    (root/'data/index.csv').write_text('wrong manifest\n')
                else:
                    checkpoint=torch.load(parent,weights_only=False);checkpoint['ema']=None;torch.save(checkpoint,parent)
                result=self.launch(root,environment)
                self.assertNotEqual(result.returncode,0)
                self.assertFalse((root/'calls.json').exists())

    def test_all_submission_paths_for_three_children_are_preserved_before_any_training(self):
        for name in NAMES:
            for suffix in ('','.zip','.validation.json','.zip.comet.json','.predict.log','.comet.log'):
                with self.subTest(name=name,suffix=suffix), tempfile.TemporaryDirectory() as directory:
                    root=Path(directory);environment,_=self.fixture(root)
                    (root/'submissions').mkdir()
                    path=root/'submissions'/(name+suffix)
                    if suffix:path.write_text('preserve synthetic existing artifact')
                    else:path.mkdir()
                    before={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()}
                    result=self.launch(root,environment)
                    self.assertNotEqual(result.returncode,0)
                    self.assertIn('Preserve existing follow-up submission',result.stderr)
                    self.assertFalse((root/'calls.json').exists())
                    self.assertEqual(before,{str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_training_failure_or_parent_mutation_stops_all_later_runs(self):
        for failure,value,failed_index in (('FAIL_RUN_NAME',NAMES[0],0),('FAIL_RUN_NAME',NAMES[1],1),
                                           ('MUTATE_PARENT','1',0)):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);environment,_=self.fixture(root)
                result=self.launch(root,{**environment,failure:value})
                self.assertNotEqual(result.returncode,0)
                if failure=='FAIL_RUN_NAME':self.assertEqual(result.returncode,37)
                self.assertEqual(len(json.loads((root/'calls.json').read_text())),failed_index+1)
                for name in NAMES[failed_index+1:]:self.assertFalse((root/'runs'/name).exists())
                self.assertEqual(json.loads((root/'events.json').read_text()),
                    [action+':'+name for name in NAMES[:failed_index] for action in ('train','prepare')]
                    + ['train:'+NAMES[failed_index]])

    def test_prepare_failure_stops_before_the_next_training(self):
        for failed_index in (0,1):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);environment,_=self.fixture(root)
                result=self.launch(root,{**environment,'FAIL_PREPARE_NAME':NAMES[failed_index]})
                self.assertEqual(result.returncode,41,result.stdout+result.stderr)
                self.assertEqual(len(json.loads((root/'calls.json').read_text())),failed_index+1)
                self.assertEqual(json.loads((root/'events.json').read_text()),
                    [action+':'+name for name in NAMES[:failed_index+1] for action in ('train','prepare')])
                for name in NAMES[failed_index+1:]:self.assertFalse((root/'runs'/name).exists())

    def test_stage2_focus_is_one_matched_single_warm_run_then_one_prepare(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);environment,parent=self.fixture(root)
            result=subprocess.run(['bash','scripts/train_final_maxvit_stage2_focus.sh'],cwd=root,
                env=environment,capture_output=True,text=True,timeout=40)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            calls=json.loads((root/'calls.json').read_text());self.assertEqual(len(calls),1)
            name='maxvit-576-fusion-posdice-warm-stage2-99'
            expected=shlex.split('-m aic.train')+['--data',str(root/'data'),'--index',str(root/'data/index.csv')]
            expected+=shlex.split('--prepared-index --native-val --encoder tu-maxvit_tiny_tf_512.in1k --encoder-weights none '
                '--encoder-normalization --forensic-fusion --decoder unet --decoder-channels 64 32 16 8 8 '
                '--size 576 --epochs 6 --batch-size 8 --epoch-samples 16000 --num-workers 6 --channels-last --seed 42 '
                '--lr 0.00003 --encoder-lr-scale 1 --ema-decay 0.99 --neg-fraction 0.3 --stage2-fraction 0.99 '
                '--aug-preset base --stage2-aug-preset lightfreq --num-experts 1')
            expected+=['--init-from',str(parent),'--init-from-ema','--positive-only-dice','--out',str(root/'runs'/name),
                '--comet-project','aiijc26-slava-stage2-eda-moe','--comet-name',name]
            self.assertEqual(calls[0],expected)
            self.assertEqual(json.loads((root/'events.json').read_text()),['train:'+name,'prepare:'+name])

    def test_stage2_focus_protects_outputs_and_does_not_prepare_after_training_failure(self):
        name='maxvit-576-fusion-posdice-warm-stage2-99'
        for failure in ('run','','.zip','.validation.json','.zip.comet.json','.predict.log','.comet.log',
                        'manifest','parent-sha','train','mutate'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);environment,_=self.fixture(root)
                if failure=='run':(root/'runs'/name).mkdir()
                elif failure=='manifest':(root/'data/index.csv').write_text('wrong manifest\n')
                elif failure=='parent-sha':
                    launcher=root/'scripts/train_final_maxvit_stage2_focus.sh'
                    digest=hashlib.sha256((root/'runs/maxvit-576-fusion-posdice/best.pth').read_bytes()).hexdigest()
                    launcher.write_text(launcher.read_text().replace(digest,'0'*64))
                elif failure not in ('train','mutate'):
                    (root/'submissions').mkdir();path=root/'submissions'/(name+failure)
                    path.write_text('preserve') if failure else path.mkdir()
                else:environment.update({'FAIL_RUN_NAME':name} if failure=='train' else {'MUTATE_PARENT':'1'})
                result=subprocess.run(['bash','scripts/train_final_maxvit_stage2_focus.sh'],cwd=root,
                    env=environment,capture_output=True,text=True,timeout=40)
                self.assertNotEqual(result.returncode,0)
                if failure in ('train','mutate'):
                    self.assertEqual(json.loads((root/'events.json').read_text()),['train:'+name])
                else:self.assertFalse((root/'calls.json').exists())
                if failure!='.zip':self.assertFalse((root/'submissions'/(name+'.zip')).exists())


if __name__=='__main__':
    unittest.main()
