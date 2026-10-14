import unittest

import numpy as np
import pandas as pd

from aic.engine import ValStats
from aic.train import warmstart_validation


class WarmstartValidationTest(unittest.TestCase):
    def test_parent_thresholds_and_only_stage2_val_determine_transfer_check(self):
        stats = ValStats(thresholds=np.array([.5, .9]),
                         dice=np.array([[0., 0.], [.4, .8], [0., 0.]]),
                         area=np.array([[1., 1.], [.1, .05], [.03, 0.]]),
                         label=np.array([1, 1, 0]), cls_prob=np.array([1., .9, .8]),
                         kind=np.array(["edit", "edit", "src_neg"]))
        index = pd.DataFrame({"stage": ["stage1", "stage2", "stage2"]})
        expected = 2 * .8 / 1.8
        parent = dict(threshold=.9, cls_threshold=.5, min_area=0., aic=expected)
        metrics = warmstart_validation(stats, index, parent)
        self.assertAlmostEqual(metrics["aic"], expected)
        self.assertEqual(metrics["dice_pos"], .8)
        self.assertEqual(metrics["fpr_neg"], 0)
        self.assertAlmostEqual(metrics["aic_delta"], 0)
        with self.assertRaisesRegex(ValueError, "differs"):
            warmstart_validation(stats, index, {**parent, "aic": .7})
        with self.assertRaisesRegex(ValueError, "threshold"):
            warmstart_validation(stats, index, {**parent, "threshold": .8})
        with self.assertRaisesRegex(ValueError, "positive and clean"):
            warmstart_validation(stats, pd.DataFrame({"stage": ["stage1"] * 3}), parent)


if __name__ == "__main__":
    unittest.main()
