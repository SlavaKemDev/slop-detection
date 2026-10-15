import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch

from aic import train
from aic.engine import cosine_scheduler_with_warmup
from scripts.smoke_test import _make_data


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Conv2d(3, 1, 1)

    def forward(self, images):
        logits = self.head(images)
        return logits, logits.mean((2, 3))


class CometResumeTest(unittest.TestCase):
    def test_same_output_resumes_same_key_optimizer_and_epoch(self):
        previous_key = "0" * 32
        experiment = mock.Mock(url="https://www.comet.com/example/resume")
        experiment.get_key.return_value = previous_key
        comet = types.ModuleType("comet_ml")
        comet.Experiment = mock.Mock(side_effect=AssertionError("Resume must not create a new experiment"))
        comet.ExistingExperiment = mock.Mock(return_value=experiment)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, _ = _make_data(root)
            table = pd.read_csv(data / "stage1/train.csv")
            rows = []
            for i in (0, 6, 2, 8, 1, 7):
                row = table.iloc[i]
                rows.append(dict(img_path=row.chng_img_path, mask_path=row.gt_path,
                                 label=int(i < 6), group=str(i), split="val" if i in (1, 7) else "train",
                                 stage="stage1" if i in (2, 8) else "stage2",
                                 kind="stage2_pos" if i < 6 else "src_neg",
                                 recompress=0, source="ps", area_frac=.1 if i < 6 else 0))
            manifest = root / "index.csv"
            pd.DataFrame(rows).to_csv(manifest, index=False)
            out = root / "run"
            out.mkdir()
            (out / "comet.json").write_text(json.dumps(dict(key=previous_key, url=experiment.url)))
            model = TinyModel()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            scheduler = cosine_scheduler_with_warmup(optimizer, 2, 0)
            sum(p.sum() for p in model.parameters()).backward()
            optimizer.step()
            scheduler.step()
            resume = out / "last.pth"
            torch.save(dict(epoch=1, model=model.state_dict(), ema=None, optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), scaler={}, history=[dict(epoch=1, aic=0)],
                            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()), resume)
            command = ["aic.train", "--data", str(data), "--index", str(manifest), "--prepared-index",
                       "--native-val", "--out", str(out), "--resume", str(resume), "--epochs", "2",
                       "--batch-size", "2", "--epoch-samples", "2",
                       "--size", "8", "--num-workers", "0", "--ema-decay", "0", "--lr", ".001",
                       "--encoder-weights", "none", "--comet-project", "synthetic-resume-test"]
            with mock.patch.object(sys, "argv", command), mock.patch.dict(sys.modules, comet_ml=comet), \
                    mock.patch.dict("os.environ", COMET_API_KEY="synthetic", COMET_WORKSPACE="synthetic"), \
                    mock.patch.object(train, "build_model", side_effect=lambda **kwargs: TinyModel()), \
                    mock.patch("torch.cuda.is_available", return_value=False):
                train.main()
            comet.Experiment.assert_not_called()
            comet.ExistingExperiment.assert_called_once()
            self.assertEqual(comet.ExistingExperiment.call_args.kwargs["previous_experiment"], previous_key)
            self.assertEqual(json.loads((out / "comet.json").read_text())["key"], previous_key)
            experiment.set_name.assert_not_called()
            self.assertEqual(experiment.log_metrics.call_args.kwargs["step"], 2)
            experiment.end.assert_called_once()
            saved = torch.load(resume, map_location="cpu", weights_only=False)
            self.assertEqual(saved["epoch"], 2)
            self.assertFalse(saved["args"]["encoder_normalization"])
            self.assertEqual([r["epoch"] for r in saved["history"]], [1, 2])
            self.assertTrue(all(s["step"].item() == 2 for s in saved["optimizer"]["state"].values()))


if __name__ == "__main__":
    unittest.main()
