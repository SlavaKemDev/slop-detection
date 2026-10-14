"""Offline smoke: fixed final split, native validation, routed training and PNG export."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.smoke_test import _make_data, _verify_submission


def main():
    project = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="aic-final-smoke-") as temporary:
        root = Path(temporary)
        data, test_csv = _make_data(root)
        table = pd.read_csv(data / "stage1/train.csv")
        rows = []
        for i, row in enumerate(table.itertuples(index=False)):
            stage = "stage2" if i % 2 else "stage1"
            split = "val" if i in (4, 5, 8, 9) else "train"
            common = dict(group=str(i), split=split, stage=stage, recompress=0)
            rows.append(dict(**common, img_path=row.chng_img_path, mask_path=row.gt_path,
                             label=int(i < 6), source="flux1dev" if i % 2 else "ps",
                             kind=f"{stage}_{'pos' if i < 6 else 'neg'}", area_frac=24*28/(72*80) if i < 6 else 0))
            rows.append(dict(**common, img_path=row.orgl_img_path, mask_path="", label=0,
                             source=stage, kind="src_neg"))
            rows[-1]["area_frac"] = 0
        manifest = root / "index.csv"
        pd.DataFrame(rows).to_csv(manifest, index=False)
        run = root / "run"
        subprocess.run([sys.executable, "-m", "aic.train", "--data", str(data),
                        "--index", str(manifest), "--prepared-index", "--out", str(run),
                        "--encoder", "resnet18", "--encoder-weights", "none",
                        "--num-experts", "2", "--size", "64", "--epochs", "1",
                        "--batch-size", "4", "--epoch-samples", "8", "--num-workers", "0",
                        "--ema-decay", "0", "--native-val", "--no-forensic-stem", "--channels-last"],
                       cwd=project, check=True)
        assert (run / "best.pth").exists() and (run / "last.pth").exists()
        assert (run / "split.json").exists()
        submission = root / "submission"
        subprocess.run([sys.executable, "-m", "aic.predict", "--data", str(test_csv.parent),
                        "--test-csv", str(test_csv), "--checkpoint", str(run / "best.pth"),
                        "--out", str(submission), "--path-prefix", "", "--batch-size", "2",
                        "--num-workers", "0", "--zip"], cwd=project, check=True)
        _verify_submission(Path(str(submission) + ".zip"), [(75, 61), (69, 83), (92, 70)])
        print("final smoke passed: fixed split, routed gradients, native metrics, binary native-size PNGs")


if __name__ == "__main__":
    main()
