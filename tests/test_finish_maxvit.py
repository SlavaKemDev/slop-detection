import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
NAME = 'maxvit-576-fusion-posdice'
MANIFEST = '2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329'
STUB = '''import json, os, sys
from pathlib import Path
mode, *args = sys.argv[1:]
states = Path(os.environ['STATE_FILE'])
pending = json.loads(states.read_text())
trace = Path(os.environ['TRACE_FILE'])
if mode == 'ps':
    state = pending.pop(0)
    states.write_text(json.dumps(pending))
    if state is None: sys.exit(1)
    print(state)
else:
    assert not pending, 'A GPU helper ran while the supplied training PID was live'
    with trace.open('a') as stream: stream.write(json.dumps([mode, *args]) + '\\n')
    if mode == 'prepare':
        if os.environ.get('FAIL_PREPARE'): sys.exit(37)
        run, name = Path(args[0]), args[1]
        assert (run / 'best.pth').is_file()
        output = Path(os.environ['FINAL_SUBMISSION_DIR']) / name
        output.mkdir()
        output.with_suffix('.zip').write_bytes(b'synthetic ZIP')
    else:
        assert args[0] == 'scripts/evaluate_final_thresholds.py'
        output = Path(args[args.index('--out') + 1])
        output.mkdir()
        (output / 'best.pth').write_bytes(b'frozen synthetic tail')
'''


class FinishMaxvitTest(unittest.TestCase):
    def fixture(self, root, states=('R', 'S', 'Z')):
        scripts, bins = root / 'scripts', root / 'bin'
        scripts.mkdir(); bins.mkdir()
        data, runs, submissions = root / 'data', root / 'runs', root / 'submissions'
        data.mkdir(); submissions.mkdir()
        (data / 'index.csv').write_text('img_path,split\nfixture.jpg,train\n')
        digest = hashlib.sha256((data / 'index.csv').read_bytes()).hexdigest()
        source = (PROJECT / 'scripts/finish_final_maxvit.sh').read_text()
        self.assertEqual(source.count(MANIFEST), 1)
        (scripts / 'finish_final_maxvit.sh').write_text(source.replace(MANIFEST, digest))
        (scripts / 'stub.py').write_text(STUB)
        for path, mode in [(bins / 'ps', 'ps'), (scripts / 'run_comet.sh', 'comet'),
                           (scripts / 'prepare_final_submission.sh', 'prepare')]:
            path.write_text('#!/usr/bin/env bash\nexec ' + shlex.quote(sys.executable)
                            + ' ' + shlex.quote(str(scripts / 'stub.py')) + ' ' + mode + ' "$@"\n')
            path.chmod(0o755)
        (bins / 'sleep').write_text('#!/usr/bin/env bash\nexit 0\n')
        (bins / 'sleep').chmod(0o755)
        (bins / 'python').write_text('#!/usr/bin/env bash\nexec ' + shlex.quote(sys.executable) + ' "$@"\n')
        (bins / 'python').chmod(0o755)
        run = runs / NAME
        run.mkdir(parents=True)
        for filename, value in [('config.json', {'epochs': 16}),
                                ('history.json', [{'epoch': i, 'aic': i / 20} for i in range(1, 17)]),
                                ('best.json', {'aic': .8}), ('split.json', {'manifest_sha256': digest})]:
            (run / filename).write_text(json.dumps(value))
        (run / 'best.pth').write_bytes(b'preserve synthetic trained checkpoint')
        (root / 'states.json').write_text(json.dumps(states))
        return {**os.environ, 'PATH': str(bins) + os.pathsep + os.environ['PATH'],
                'FINAL_RUN_DIR': str(runs), 'FINAL_DATA_DIR': str(data),
                'FINAL_SUBMISSION_DIR': str(submissions), 'FINAL_PRIORITY_EXIT': str(root / 'exit'),
                'STATE_FILE': str(root / 'states.json'), 'TRACE_FILE': str(root / 'trace.jsonl')}

    def launch(self, root, env, args=('2147483647',)):
        return subprocess.run(['bash', 'scripts/finish_final_maxvit.sh', *args], cwd=root, env=env,
                              text=True, capture_output=True, timeout=10)

    def test_live_pid_then_zombie_runs_only_raw_tail_and_two_submissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); env = self.fixture(root)
            result = self.launch(root, env)
            self.assertEqual(result.returncode, 0, result.stderr)
            run = root / 'runs' / NAME
            self.assertEqual([json.loads(x) for x in (root / 'trace.jsonl').read_text().splitlines()], [
                ['prepare', str(run), NAME],
                ['comet', 'scripts/evaluate_final_thresholds.py', '--checkpoint', str(run / 'best.pth'),
                 '--index', str(root / 'data/index.csv'), '--data', str(root / 'data'),
                 '--out', str(run) + '-threshold-tail'],
                ['prepare', str(run) + '-threshold-tail', NAME + '-threshold-tail']])
            self.assertEqual((root / 'exit').read_text().strip(), '0')
            self.assertEqual({p.name for p in (root / 'submissions').glob('*.zip')},
                             {NAME + '.zip', NAME + '-threshold-tail.zip'})

    def test_incomplete_or_changed_training_metadata_blocks_every_gpu_helper(self):
        cases = [('config.json', {'epochs': 15}),
                 ('history.json', [{'epoch': i, 'aic': .8} for i in range(1, 16)]),
                 ('history.json', [{'epoch': 1, 'aic': .8}] * 16),
                 ('history.json', [{'epoch': i, 'aic': float('nan')} for i in range(1, 17)]),
                 ('best.json', {'aic': .7}), ('split.json', {'manifest_sha256': 'changed'}),
                 ('index.csv', None)]
        for filename, value in cases:
            with self.subTest(filename=filename, value=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); env = self.fixture(root, (None,))
                path = root / 'data/index.csv' if value is None else root / 'runs' / NAME / filename
                path.write_text('changed' if value is None else json.dumps(value))
                result = self.launch(root, env)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((root / 'trace.jsonl').exists())
                self.assertEqual((root / 'runs' / NAME / 'best.pth').read_bytes(),
                                 b'preserve synthetic trained checkpoint')
                self.assertNotEqual((root / 'exit').read_text().strip(), '0')

    def test_existing_outputs_are_preserved_before_any_helper(self):
        for relative in ['submissions/' + NAME + '.zip', 'submissions/' + NAME + '-threshold-tail.zip',
                         'runs/' + NAME + '-threshold-tail', 'submissions/' + NAME + '.zip.comet.json']:
            with self.subTest(path=relative), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); env = self.fixture(root, ('Z',)); output = root / relative
                output.write_bytes(b'preserve existing output')
                result = self.launch(root, env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Preserve existing', result.stderr)
                self.assertEqual(output.read_bytes(), b'preserve existing output')
                self.assertFalse((root / 'trace.jsonl').exists())

    def test_required_pid_and_failed_submission_stop_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); env = self.fixture(root, ('Z',))
            for args in [(), ('0',), ('-1',), ('not-a-pid',), ('1', '2')]:
                self.assertNotEqual(self.launch(root, env, args).returncode, 0)
                self.assertFalse((root / 'trace.jsonl').exists())
            result = self.launch(root, {**env, 'FAIL_PREPARE': '1'})
            self.assertEqual(result.returncode, 37)
            self.assertEqual((root / 'exit').read_text().strip(), '37')
            self.assertEqual(len((root / 'trace.jsonl').read_text().splitlines()), 1)


if __name__ == '__main__':
    unittest.main()
