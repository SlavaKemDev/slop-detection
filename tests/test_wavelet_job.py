from __future__ import annotations

from wavelet_train_job import build_train_args, learning_rate_matches


def test_wavelet_pair_differs_only_by_variant_and_names() -> None:
    detail = build_train_args("detail")
    ll_only = build_train_args("ll_only")
    assert "--architecture" in detail
    assert detail[detail.index("--architecture") + 1] == "wavelet"
    assert detail[detail.index("--lr-schedule") + 1] == "constant"
    assert detail[detail.index("--warmup-ratio") + 1] == "0"
    assert detail[detail.index("--epoch-samples") + 1] == "25000"
    assert detail[detail.index("--wavelet-variant") + 1] == "detail"
    assert ll_only[ll_only.index("--wavelet-variant") + 1] == "ll_only"

    normalized_detail = ["<variant>" if value == "detail" else
                         "<name>" if "wavelet_detail" in value else value
                         for value in detail]
    normalized_ll = ["<variant>" if value == "ll_only" else
                     "<name>" if "wavelet_ll_only" in value else value
                     for value in ll_only]
    assert normalized_detail == normalized_ll


def test_learning_rate_contract_accepts_float_roundoff_but_rejects_real_drift() -> None:
    computed_detail_lr = 1.5e-5 * 10.0
    assert computed_detail_lr != 1.5e-4
    assert learning_rate_matches(computed_detail_lr, 1.5e-4)
    assert not learning_rate_matches(1.6e-4, 1.5e-4)
