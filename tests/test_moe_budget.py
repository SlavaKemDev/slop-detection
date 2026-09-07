from aic.moe_flops import measure


def test_every_moe_route_has_two_gflops_of_margin():
    result = measure("cpu")
    assert result["passed"], result["errors"]
    assert result["minimum_margin_gflops"] >= 2.0
