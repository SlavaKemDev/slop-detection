from __future__ import annotations

import numpy as np

from aic.moe_policy import DeploymentPolicy, postprocess_probability


def test_policy_suppresses_by_selected_experts_v5_classifier():
    probability = np.ones((8, 8), dtype=np.float32)
    policy = DeploymentPolicy(pixel_threshold=0.5, cls_threshold=0.7)
    assert not postprocess_probability(probability, 0.69, 8, 8, policy).any()
    assert postprocess_probability(probability, 0.71, 8, 8, policy).all()


def test_policy_suppresses_small_mask():
    probability = np.zeros((10, 10), dtype=np.float32)
    probability[0, 0] = 1.0
    policy = DeploymentPolicy(pixel_threshold=0.5, cls_threshold=0.0, min_area=0.02)
    assert not postprocess_probability(probability, 1.0, 10, 10, policy).any()
