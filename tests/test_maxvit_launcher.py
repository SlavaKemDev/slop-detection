import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


class MaxvitLauncherTest(unittest.TestCase):
    def fixture(self, root):
        scripts = root / "scripts"
        scripts.mkdir()
        shutil.copyfile(PROJECT / "scripts/train_final_maxvit.sh", scripts / "train_final_maxvit.sh")
        (scripts / "run_comet.sh").write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\nexec ' + shlex.quote(sys.executable)
            + ' "$(dirname "$0")/capture.py" "$@"\n')
        (scripts / "capture.py").write_text(
            'import json, os, sys\nfrom pathlib import Path\n'
            'Path(os.environ["CALLS_FILE"]).write_text(json.dumps(sys.argv[1:]))\n'
            'out = Path(sys.argv[sys.argv.index("--out") + 1])\n'
            'out.mkdir(parents=True)\n(out / "best.pth").write_text("synthetic checkpoint")\n')
        data = root / "data"
        data.mkdir()
        (data / "index.csv").write_text("img_path,split\nfixture.jpg,train\n")
        return {**os.environ, "FINAL_DATA_DIR": str(data), "FINAL_RUN_DIR": str(root / "runs"),
                "CALLS_FILE": str(root / "calls.json")}

    def launch(self, root, environment):
        return subprocess.run(["bash", "scripts/train_final_maxvit.sh"], cwd=root, env=environment,
                              text=True, capture_output=True, timeout=10)

    def test_exact_controlled_arguments_and_existing_run_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = self.fixture(root)
            result = self.launch(root, environment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads((root / "calls.json").read_text()), [
                "-m", "aic.train", "--data", str(root / "data"), "--index", str(root / "data/index.csv"),
                "--prepared-index", "--native-val", "--encoder", "tu-maxvit_tiny_tf_512.in1k",
                "--encoder-weights", "imagenet", "--encoder-normalization", "--decoder", "unet", "--size", "512", "--epochs", "10",
                "--batch-size", "8", "--epoch-samples", "12000", "--num-workers", "6", "--channels-last",
                "--lr", "0.0002", "--ema-decay", "0.99", "--neg-fraction", "0.3", "--stage2-fraction", "0.75",
                "--aug-preset", "base", "--num-experts", "1", "--out", str(root / "runs/maxvit-512-single"),
                "--comet-project", "aiijc26-slava-stage2-eda-moe", "--comet-name", "maxvit-512-single"])
            before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            result = self.launch(root, environment)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("preserve its checkpoints", result.stderr)
            self.assertEqual({p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}, before)

    def test_missing_manifest_prevents_any_training_or_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = self.fixture(root)
            (root / "data/index.csv").unlink()
            result = self.launch(root, environment)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Prepared final manifest required", result.stderr)
            self.assertFalse((root / "calls.json").exists())
            self.assertFalse((root / "runs").exists())


if __name__ == "__main__":
    unittest.main()
