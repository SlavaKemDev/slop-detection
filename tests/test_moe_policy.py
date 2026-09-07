from __future__ import annotations

import numpy as np
import pandas as pd

from aic.engine import ValStats
from aic.index import split_index_three_way
from aic.moe_policy import DeploymentPolicy, decide_routes_numpy, score_policy, tune_policy


def _stats(dice):
    return ValStats(
        thresholds=np.array([0.5]),
        dice=np.asarray(dice, dtype=float).reshape(-1, 1),
        area=np.array([[0.0], [0.03], [0.20]]),
        label=np.array([0.0, 1.0, 1.0]),
        cls_prob=np.ones(3),
        kind=np.array(["stage1_neg", "stage1_pos", "stage1_pos"]),
    )


def test_policy_score_uses_predicted_routes_not_ground_truth_area():
    probability = np.array([
        [0.9, 0.05, 0.05],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
    ])
    subtle = _stats([0.0, 1.0, 0.1])
    obvious = _stats([0.0, 0.2, 0.8])
    result = score_policy(probability, subtle, obvious, DeploymentPolicy())
    assert result["route_counts"] == {"clean": 1, "subtle": 1, "obvious": 1}
    assert np.isclose(result["dice_pos"], 0.9)


def test_router_policy_is_two_stage():
    probability = np.array([[0.4, 0.35, 0.25], [0.6, 0.05, 0.35]])
    routes = decide_routes_numpy(probability, DeploymentPolicy())
    assert routes.tolist() == [1, 0]


def test_tuning_optimizes_the_complete_predicted_route_policy():
    probability = np.array([
        [0.9, 0.05, 0.05],
        [0.6, 0.35, 0.05],
        [0.1, 0.1, 0.8],
    ])
    subtle = _stats([0.0, 1.0, 0.1])
    obvious = _stats([0.0, 0.2, 0.8])
    baseline = score_policy(probability, subtle, obvious, DeploymentPolicy())
    policy, tuned = tune_policy(probability, subtle, obvious, max_rounds=2)
    assert tuned["aic"] >= baseline["aic"]
    assert policy.fake_threshold <= 0.4


def test_three_way_split_is_group_disjoint_and_deterministic():
    rows = []
    for index in range(30):
        rows.append({
            "group": f"g{index}",
            "kind": "stage1_neg" if index < 10 else "stage1_pos",
            "label": 0 if index < 10 else 1,
        })
    frame = pd.DataFrame(rows)
    first = split_index_three_way(frame, 0.2, 0.2, 7, 0.2, 0.2)
    second = split_index_three_way(frame, 0.2, 0.2, 7, 0.2, 0.2)
    for left, right in zip(first, second):
        assert left["group"].tolist() == right["group"].tolist()
    train, calibration, holdout = first
    assert not (set(train.group) & set(calibration.group))
    assert not (set(train.group) & set(holdout.group))
    assert not (set(calibration.group) & set(holdout.group))
