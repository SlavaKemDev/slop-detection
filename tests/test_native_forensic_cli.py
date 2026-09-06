import sys

import pytest

from aic.train import parse_args


def test_training_parser_preserves_independent_encoder_and_forensic_sizes(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--size", "576", "--forensic-size", "1024",
                                     "--augmentation-size", "1024"])
    args = parse_args()
    assert args.size == 576 and args.forensic_size == 1024 and args.augmentation_size == 1024


@pytest.mark.parametrize("extra", [["--architecture", "wavelet"], ["--no-forensic-stem"]])
def test_training_parser_rejects_incompatible_high_res_contract(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--forensic-size", "1024", *extra])
    with pytest.raises(SystemExit):
        parse_args()
