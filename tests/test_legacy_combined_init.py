from pathlib import Path

import pytest
import torch

from continuation_experiment import prepare_selected_ema_checkpoint, sha256


def donor_fixture(path: Path, *, architecture=None, version=3):
    args = {} if architecture is None else {"architecture": architecture}
    torch.save({"args": args, "architecture_version": version, "epoch": 12,
                "model": {"weight": torch.tensor([1.0])},
                "ema": {"weight": torch.tensor([2.0])}}, path)
    return dict(expected_sha=sha256(path), expected_epoch=12,
                expected_architecture="combined", expected_architecture_version=version)


def test_legacy_metadata_requires_explicit_opt_in_and_preserves_original(tmp_path):
    donor, derived = tmp_path / "donor.pth", tmp_path / "derived.pth"
    kwargs = donor_fixture(donor)
    with pytest.raises(ValueError, match="architecture mismatch"):
        prepare_selected_ema_checkpoint(donor, derived, **kwargs)
    prepare_selected_ema_checkpoint(donor, derived, **kwargs,
                                    allow_legacy_combined_metadata=True)
    compact = torch.load(derived, weights_only=False)
    assert "architecture" not in compact["args"]
    assert compact["selected_ema_provenance"]["legacy_architecture_resolution"] == {
        "architecture": "combined", "original_field_missing": True,
        "basis": "explicit pinned-SHA version3 compatibility; strict model state validation still required",
    }
    assert torch.equal(compact["model"]["weight"], compact["ema"]["weight"])
    assert sha256(donor) == kwargs["expected_sha"]


@pytest.mark.parametrize("architecture,version", [("wavelet", 3), ("unknown", 3), (None, 4)])
def test_legacy_opt_in_does_not_accept_conflicts_or_other_versions(tmp_path, architecture, version):
    donor, derived = tmp_path / "donor.pth", tmp_path / "derived.pth"
    kwargs = donor_fixture(donor, architecture=architecture, version=version)
    with pytest.raises(ValueError, match="architecture mismatch"):
        prepare_selected_ema_checkpoint(donor, derived, **kwargs,
                                        allow_legacy_combined_metadata=True)
    assert not derived.exists()


def test_legacy_opt_in_does_not_bypass_hash_gate(tmp_path):
    donor, derived = tmp_path / "donor.pth", tmp_path / "derived.pth"
    kwargs = donor_fixture(donor)
    kwargs["expected_sha"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare_selected_ema_checkpoint(donor, derived, **kwargs,
                                        allow_legacy_combined_metadata=True)
    assert not derived.exists()
