import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from aic.index import build_index
from aic.shift_validation import score_masks
from aic.train import parse_args

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("finetune_roi_shift", ROOT / "scripts/finetune_roi_shift.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_committed_recipe_is_accepted_and_keeps_parent_split(tmp_path, monkeypatch):
    folder = ROOT / "configs/roi_shift"
    recipe = json.loads((folder / "train.json").read_text())
    monkeypatch.setattr(sys, "argv", ["train", *launcher.cli_arguments(recipe)])
    args = parse_args()
    assert args.size == 384 and args.native_crop and args.shift_max == 4
    assert args.batch_size * 2 == 12 and args.epoch_samples * 2 == 25000
    assert args.deterministic and args.drop_path == 0
    metadata = json.loads((folder / "dataset_manifest.json").read_text())
    frozen = metadata["frozen_index_original"]
    path = folder / frozen["path"]
    launcher.checked_sha(path, frozen["gzip_sha256"])
    raw = gzip.decompress(path.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == frozen["sha256"]
    index_file = tmp_path / "index.csv"
    index_file.write_bytes(raw)
    index = build_index(index_file)
    for name in ("train", "val"):
        table = index[index["split"] == name].reset_index(drop=True)
        assert len(table) == metadata[f"expanded_{name}_rows"]
        assert hashlib.sha256(table.to_csv(index=False).encode()).hexdigest() == metadata[f"expanded_{name}_sha256"]
    assert len(index[(index["split"] == "val") & (index["stage"] == "stage2")]) == 2353


@pytest.mark.parametrize("path", ["../escape.png", "/absolute.png", "test_stage2/image.png", "test/x.png"])
def test_dataset_boundary_rejects_nontraining_paths(tmp_path, path):
    with pytest.raises(ValueError):
        launcher.locate(path, [tmp_path])


def test_corrupt_inputs_fail_and_roi_metric_uses_false_alarm_rate(tmp_path):
    file = tmp_path / "input"
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        launcher.checked_sha(file, "0" * 64)
    metric = score_masks([.8, 1.0], [False, True])
    assert metric["roi_dice"] == .9 and metric["roi_fpr"] == .5
    assert metric["roi_aic"] == pytest.approx(2 * .9 * .5 / 1.4)


def test_submission_keeps_parent_inference_and_changes_only_b():
    folder = ROOT / "configs/roi_shift"
    parent = json.loads((folder / "base_policy.json").read_text())
    submission = json.loads((folder / "submission_policy.json").read_text())
    config = submission["config"].copy()
    new_b = config.pop("b")
    new_a = config.pop("a")
    parent_config = parent["config"].copy()
    parent_config.pop("b")
    old_a = parent_config.pop("a")
    assert config == parent_config
    assert new_b == ["/scratch/ws/aaturevich-aic/runs_shift/roi_shift_soup_sel_v1/best.pth"]
    parent_weights = json.loads((folder / "parent_config.json").read_text())
    assert old_a == parent_weights["a_checkpoint"]["path"]
    assert submission["checkpoint_sha256"][new_a] == parent_weights["a_checkpoint"]["sha256"]
    for key, value in submission["roi_gateA_nogate"].items():
        assert value == parent["roi_gateA_nogate"][key]
    assert set(submission["checkpoint_sha256"]) == {new_a, *new_b}
