import unittest

import numpy as np

from aic.engine import EPS, ValStats, expert_mask_thresholds, tune_expert_thresholds, tune_thresholds


class ExpertThresholdTest(unittest.TestCase):
    def test_small_mask_calibration_matches_binary_bruteforce_at_strict_one_percent_boundary(self):
        labels = np.array([1, 0] * 4)
        masks = np.zeros((8, 10, 100), dtype=bool)
        masks[labels == 1, :, :1] = True
        probs = np.full(masks.shape, .1)
        for i, count in enumerate((9, 9, 10, 10, 11, 11, 8, 12)):
            probs[i].flat[:count] = .9
            probs[i].flat[count:count+3] = .5
        cls, routes = np.array([.1, .1, .8, .1, .1, .8, .1, .1]), np.array([0, 1] * 4)
        ts, cs, areas = np.array([.3, .7]), np.array([0., .5, .9]), np.array([0., .006])
        preds = probs[:, None] >= ts[None, :, None, None]
        dice = 2 * (preds & masks[:, None]).sum((2, 3)) / (preds.sum((2, 3)) + masks.sum((1, 2))[:, None] + EPS)
        stats = ValStats(ts, dice, preds.mean((2, 3)), labels, cls)
        for small in (False, True):
            expected = {"aic": -1.}
            for t0 in ts:
                for t1 in ts:
                    for ct in cs:
                        for ma in areas:
                            pred = probs >= np.where(routes == 0, t0, t1)[:, None, None]
                            candidate_area = pred.mean((1, 2))
                            class_fail = (cls < ct) & (candidate_area >= .01) if small else cls < ct
                            pred[class_fail | (candidate_area < ma)] = False
                            d = (2 * (pred & masks).sum((1, 2)) / (pred.sum((1, 2)) + masks.sum((1, 2)) + EPS))[labels == 1].mean()
                            f = (pred.mean((1, 2))[labels == 0] >= .01).mean()
                            specificity = 1-f
                            score = 2*d*specificity/(d+specificity) if d+specificity else 0.
                            if score > expected["aic"]:
                                expected = dict(aic=score, dice_pos=d, fpr_neg=f, threshold=t0,
                                    threshold_expert0=t0, threshold_expert1=t1, cls_threshold=ct, min_area=ma)
            actual = tune_expert_thresholds(stats, routes, cs, areas, keep_small_masks=small)
            self.assertEqual(actual, expected)
            if not small:
                self.assertEqual(actual, tune_expert_thresholds(stats, routes, cs, areas))
        with self.assertRaisesRegex(ValueError, "bool"):
            tune_expert_thresholds(stats, routes, cs, areas, keep_small_masks=1)

    def test_search_matches_independent_masks_and_gates_and_contains_scalar_policy(self):
        for seed in (42, 123):
            rng = np.random.default_rng(seed)
            labels = np.array([1, 0] * 6)
            masks = rng.random((12, 8, 9)) < .3
            masks[labels == 0] = False
            probs = rng.random(masks.shape) * .55 + masks * .4
            cls = rng.random(len(labels))
            thresholds = np.array([.2, .45, .65, .85])
            cls_thresholds = np.array([0., .3, .6])
            min_areas = np.array([0., .02, .1])
            predictions = probs[:, None] >= thresholds[None, :, None, None]
            dice = 2 * (predictions & masks[:, None]).sum((2, 3)) / (
                predictions.sum((2, 3)) + masks.sum((1, 2))[:, None] + EPS)
            area = predictions.mean((2, 3))
            stats = ValStats(thresholds, dice, area, labels, cls,
                             kind=np.array(["positive", "src_neg"] * 6))
            for routes in (rng.integers(0, 2, len(labels)), np.zeros(len(labels), int),
                           np.ones(len(labels), int)):
                with self.subTest(seed=seed, routes=routes.tolist()):
                    expected = {"aic": -1.}
                    for t0 in thresholds:
                        for t1 in thresholds:
                            per_image = np.where(routes == 0, t0, t1)
                            for ct in cls_thresholds:
                                for ma in min_areas:
                                    pred = probs >= per_image[:, None, None]
                                    suppressed = (cls < ct) | (pred.mean((1, 2)) < ma)
                                    pred[suppressed] = False
                                    row_dice = 2 * (pred & masks).sum((1, 2)) / (
                                        pred.sum((1, 2)) + masks.sum((1, 2)) + EPS)
                                    d = row_dice[labels == 1].mean()
                                    f = (pred.mean((1, 2))[labels == 0] >= .01).mean()
                                    aic = 2 * d * (1 - f) / (d + 1 - f) if d + 1 - f else 0.
                                    if aic > expected["aic"]:
                                        expected = dict(aic=aic, dice_pos=d, fpr_neg=f,
                                            threshold=t0, threshold_expert0=t0, threshold_expert1=t1,
                                            cls_threshold=ct, min_area=ma)
                    actual = tune_expert_thresholds(stats, routes, cls_thresholds, min_areas)
                    for key, value in expected.items():
                        self.assertAlmostEqual(actual[key], value, places=14, msg=key)
                    self.assertEqual(actual["fpr_src_neg"], actual["fpr_neg"])
                    scalar = tune_thresholds(stats, cls_thresholds, min_areas, neg_kinds=None)
                    self.assertGreaterEqual(actual["aic"], scalar["aic"])
                    if not routes.any():
                        self.assertEqual(actual["threshold_expert1"], thresholds[0])
                    if routes.all():
                        self.assertEqual(actual["threshold_expert0"], thresholds[0])
                    np.testing.assert_array_equal(stats.dice, dice)
                    np.testing.assert_array_equal(stats.area, area)
                    np.testing.assert_array_equal(stats.thresholds, thresholds)

    def test_routes_reject_shape_noninteger_and_nonbinary_values(self):
        stats = ValStats(np.array([.5]), np.array([[1.], [0.]]), np.array([[.1], [0.]]),
                         np.array([1, 0]), np.array([.8, .2]))
        invalid = [np.array([[0, 1]]), np.array([[0], [1]]), np.array([0]),
                   np.array([0, 1, 0]), np.array(0), np.array([0., 1.]), np.array([False, True]),
                   np.array([0, 2]), np.array([-1, 1]), np.array(["0", "1"]),
                   np.array([0, 1], dtype=object), np.array([np.nan, 1])]
        for routes in invalid:
            with self.subTest(routes=routes), self.assertRaisesRegex(ValueError, "routes"):
                tune_expert_thresholds(stats, routes)

    def test_frozen_expert_thresholds_require_complete_numeric_policy_and_no_override(self):
        self.assertIsNone(expert_mask_thresholds({}, 1))
        self.assertIsNone(expert_mask_thresholds({"threshold": .7}, 2, override=.9))
        pair = dict(threshold_expert0=np.float32(.25), threshold_expert1=1)
        self.assertEqual(expert_mask_thresholds(pair, 2), (.25, 1.))
        self.assertTrue(all(type(x) is float for x in expert_mask_thresholds(pair, 2)))
        for best in ({"threshold_expert0": .5}, {"threshold_expert1": .5}):
            with self.subTest(best=best), self.assertRaisesRegex(ValueError, "Both"):
                expert_mask_thresholds(best, 2)
        for experts in (1, 3):
            with self.subTest(experts=experts), self.assertRaisesRegex(ValueError, "num_experts=2"):
                expert_mask_thresholds(pair, experts)
        for override in (0., .5):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "override"):
                expert_mask_thresholds(pair, 2, override=override)
        for key in pair:
            for invalid in (None, True, np.bool_(False), "0.5", np.nan, np.inf, -np.inf,
                            -.1, 1.1, 10**400, 1j):
                with self.subTest(key=key, invalid=invalid), self.assertRaisesRegex(ValueError, "finite numbers"):
                    expert_mask_thresholds({**pair, key: invalid}, 2)


if __name__ == "__main__":
    unittest.main()
