import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
MODELS = ("b4-768-moe", "b4-768-single-warm", "b4-768-moe-warm",
          "b4-768-single-warm-officialneg", "b4-768-single-lightfreq")
POLICIES = ("rgb_hard", "head0", "head1", "soup05", "rgb_calibrated")
FIXTURE = '''import json, os, sys, zipfile
from pathlib import Path
run = Path(os.environ["FINAL_RUN_DIR"])
mode, *args = sys.argv[1:]
def checkpoint(directory):
    directory.mkdir(parents=True)
    for name in ("best.pth", "last.pth", "best.json"):
        (directory / name).write_text("synthetic completed model")
if mode == "comet":
    script, *args = args
    out = Path(args[args.index("--out") + 1])
    parent = Path(args[args.index("--checkpoint") + 1])
    assert parent.is_file()
    if Path(script).name == "audit_validation_inference.py":
        out.mkdir()
        (out / "audit.json").write_text(json.dumps({"test_accessed": False}))
    else:
        assert Path(script).name == "evaluate_final_experts.py"
        for policy in ("rgb_hard", "head0", "head1", "soup05", "rgb_calibrated"):
            checkpoint(out / policy)
        (out / "comparison.json").write_text("synthetic completed comparison")
elif mode == "submission":
    directory, name = Path(args[0]), args[1]
    assert (directory / "best.pth").is_file()
    output = run / "submissions"
    output.mkdir(exist_ok=True)
    with zipfile.ZipFile(output / (name + ".zip"), "w") as archive:
        archive.writestr("submission.csv", "img_path,prediction_path\\nfixture.jpg,predictions/fixture_pred.png\\n")
        archive.writestr("predictions/fixture_pred.png", b"synthetic mask placeholder")
else:
    names = {"resume": "b4-768-moe", "officialneg": "b4-768-single-warm-officialneg",
             "lightfreq": "b4-768-single-lightfreq"}
    name = ("b4-768-single-warm" if args[0] == "1" else "b4-768-moe-warm") if mode == "warm" else names[mode]
    if name == "b4-768-single-warm" and os.environ.get("FAIL_SINGLE_WARM") == "1":
        sys.exit(37)
    checkpoint(run / name)
'''


class OvernightLauncherTest(unittest.TestCase):
    def fixture(self, root):
        scripts = root / "scripts"
        scripts.mkdir()
        shutil.copyfile(PROJECT / "scripts/run_final_overnight.sh", scripts / "run_final_overnight.sh")
        (scripts / "fixture.py").write_text(FIXTURE)
        for script, mode in {"run_comet.sh": "comet", "resume_final_moe.sh": "resume",
                             "prepare_final_submission.sh": "submission", "train_final_warm_moe.sh": "warm",
                             "train_final_warm_officialneg.sh": "officialneg",
                             "train_final_lightfreq.sh": "lightfreq"}.items():
            (scripts / script).write_text(
                f'#!/usr/bin/env bash\nset -euo pipefail\nexec {shlex.quote(sys.executable)} '
                f'"$(dirname "$0")/fixture.py" {mode} "$@"\n')
        run, logs = root / "models", root / "logs"
        baseline = run / "b4-768-single"
        baseline.mkdir(parents=True)
        (baseline / "best.pth").write_text("already completed baseline")
        (baseline / "best.json").write_text("already selected thresholds")
        return {**os.environ, "FINAL_RUN_DIR": str(run), "FINAL_LOG_DIR": str(logs)}

    def launch(self, root, environment):
        return subprocess.run(["bash", "scripts/run_final_overnight.sh"], cwd=root, env=environment,
                              text=True, capture_output=True, timeout=30)

    def snapshot(self, root):
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def test_every_completed_model_and_policy_has_saved_submission_and_rerun_preserves_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = self.fixture(root)
            result = self.launch(root, environment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run, logs = root / "models", root / "logs"
            names = set(MODELS) | {f"{model}-{policy}" for model in (MODELS[0], MODELS[2]) for policy in POLICIES}
            self.assertEqual({p.stem for p in (run / "submissions").glob("*.zip")}, names)
            for name in names:
                with zipfile.ZipFile(run / "submissions" / f"{name}.zip") as archive:
                    self.assertIn("submission.csv", archive.namelist())
                    self.assertIn("predictions/fixture_pred.png", archive.read("submission.csv").decode())
                    self.assertTrue(archive.read("predictions/fixture_pred.png"))
            self.assertEqual((logs / "exit").read_text().strip(), "0")
            self.assertEqual((logs / "current").read_text().strip(), "complete")
            before = self.snapshot(root)
            self.assertNotEqual(self.launch(root, environment).returncode, 0)
            self.assertEqual(self.snapshot(root), before)

    def test_single_warm_failure_stops_later_models_and_retains_last_completed_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {**self.fixture(root), "FAIL_SINGLE_WARM": "1"}
            result = self.launch(root, environment)
            self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
            run, logs = root / "models", root / "logs"
            self.assertEqual((logs / "exit").read_text().strip(), "37")
            self.assertEqual((logs / "current").read_text().strip(), "single-warm")
            self.assertEqual({p.parent.name for p in run.rglob("best.pth")}, {"b4-768-single", "b4-768-moe"})
            self.assertEqual({p.stem for p in (run / "submissions").glob("*.zip")}, {"b4-768-moe"})
            self.assertFalse(any(run.glob("*-posthoc")))
            before = self.snapshot(root)
            self.assertNotEqual(self.launch(root, environment).returncode, 0)
            self.assertEqual(self.snapshot(root), before)


if __name__ == "__main__":
    unittest.main()
