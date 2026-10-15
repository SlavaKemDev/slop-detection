import unittest

import numpy as np

from aic.engine import (EPS, FPR_AREA_THRESHOLD, ValStats, aic_from_stats,
                        suppressed_by_gates, tune_thresholds)


class SmallMaskGatesTest(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(42)
        labels = np.array([1]*12+[0]*12)
        gt = np.zeros((24,20,25),bool)
        probabilities = np.zeros(gt.shape)
        for i in range(24):
            count = (1,4,5,6,12,30)[i%6]
            locations = rng.permutation(500)
            probabilities[i].flat[locations[:count]] = .95
            probabilities[i].flat[locations[count:count+3]] = .6
            if labels[i]:
                gt[i].flat[locations[:max(1,count//2)]] = True
        cls = rng.random(24)
        thresholds = np.array([.4,.8])
        predictions = probabilities[:,None]>=thresholds[None,:,None,None]
        dice = 2*(predictions & gt[:,None]).sum((2,3)) / (
            predictions.sum((2,3))+gt.sum((1,2))[:,None]+EPS)
        area = predictions.mean((2,3))
        kinds = np.array(['positive']*12+['src_neg','stage1_neg']*6)
        return ValStats(thresholds,dice,area,labels,cls,kind=kinds), predictions, gt

    def direct_masks(self, predictions, gt, labels, cls, ct, ma, keep_small, neg_kinds=None, kinds=None):
        masks = predictions.copy()
        for i,mask in enumerate(masks):
            # Integer pixel counts independently express the exact 1% boundary for these 500-pixel images.
            class_failure = cls[i]<ct and (not keep_small or mask.sum()*100>=mask.size)
            if class_failure or mask.mean()<ma:
                masks[i] = False
        dice = 2*(masks & gt).sum((1,2))/(masks.sum((1,2))+gt.sum((1,2))+EPS)
        alarm = masks.sum((1,2))*100 >= masks.shape[1]*masks.shape[2]
        pos = labels>.5
        negative = ~pos
        if neg_kinds is not None and kinds is not None:
            negative = negative & np.isin(kinds,neg_kinds)
        d = float(dice[pos].mean()); f = float(alarm[negative].mean())
        specificity = 1-f
        out = dict(aic=2*d*specificity/(d+specificity) if d+specificity else 0.,dice_pos=d,fpr_neg=f)
        if kinds is not None:
            for kind in ('stage1_neg','src_neg'):
                selected = (~pos) & (kinds==kind)
                if selected.any():out['fpr_'+kind] = float(alarm[selected].mean())
        return out,dice,alarm

    def test_strict_native_scalar_and_float32_float64_array_boundary_and_min_area(self):
        for dtype in (np.float32,np.float64):
            center = dtype(FPR_AREA_THRESHOLD)
            edges = np.array([np.nextafter(center,dtype(0)),center,np.nextafter(center,dtype(1))],dtype=dtype)
            cls = np.zeros(3,dtype=dtype)
            np.testing.assert_array_equal(suppressed_by_gates(cls,edges,.5,0.,True),[False,True,True])
            np.testing.assert_array_equal(edges>=FPR_AREA_THRESHOLD,[False,True,True])
            for value in edges:
                result = suppressed_by_gates(dtype(0),value,.5,0.,True)
                self.assertEqual(result,value>=FPR_AREA_THRESHOLD)
                self.assertIsInstance(result,(bool,np.bool_))
            # The minimum-area gate still erases tiny masks regardless of class status.
            np.testing.assert_array_equal(suppressed_by_gates(cls,edges,.5,.02,True),[True,True,True])
        for pixels,expected in ((99,False),(100,True),(101,True)):
            mask = np.zeros((100,100),bool);mask.flat[:pixels]=True
            self.assertEqual(suppressed_by_gates(.1,mask.mean(),.5,0.,True),expected)
        for value in (.009,.01,.011):
            result = suppressed_by_gates(.1,value,.5,0.,True)
            self.assertIs(type(result),bool)
            self.assertEqual(result,value>=FPR_AREA_THRESHOLD)

    def test_flag_requires_python_bool(self):
        stats,_,_ = self.fixture()
        for value in (None,0,1,'true',np.bool_(True),np.array(True),{},[]):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'bool'):
                suppressed_by_gates(.1,.005,.5,0.,value)
            with self.assertRaisesRegex(ValueError,'bool'):
                aic_from_stats(stats,0,.5,0.,keep_small_masks=value)
            with self.assertRaisesRegex(ValueError,'bool'):
                tune_thresholds(stats,keep_small_masks=value)

    def test_default_legacy_exact_metrics_and_input_arrays_unchanged(self):
        stats,predictions,gt = self.fixture()
        before = [value.copy() for value in (stats.dice,stats.area,stats.cls_prob)]
        for ct in (0.,.5,.9):
            for ma in (0.,.004,.02):
                expected_suppression = (stats.cls_prob<ct) | (stats.area[:,0]<ma)
                np.testing.assert_array_equal(suppressed_by_gates(stats.cls_prob,stats.area[:,0],ct,ma),expected_suppression)
                for ti in range(2):
                    for negative in (None,('stage1_neg',)):
                        expected,_,_ = self.direct_masks(predictions[:,ti],gt,stats.label,stats.cls_prob,ct,ma,False,
                                                        negative,stats.kind)
                        self.assertEqual(aic_from_stats(stats,ti,ct,ma,negative),expected)
                        self.assertEqual(aic_from_stats(stats,ti,ct,ma,negative,False),expected)
        for actual,expected in zip((stats.dice,stats.area,stats.cls_prob),before):
            np.testing.assert_array_equal(actual,expected)

    def test_binary_mask_pointwise_dominance_and_identical_negative_alarm_bits(self):
        stats,predictions,gt = self.fixture()
        positive = stats.label>.5
        improved = 0
        for ti in range(2):
            for ct in (0.,.5,.9):
                for ma in (0.,.004,.02):
                    old,old_d,old_alarm = self.direct_masks(predictions[:,ti],gt,stats.label,stats.cls_prob,ct,ma,False)
                    new,new_d,new_alarm = self.direct_masks(predictions[:,ti],gt,stats.label,stats.cls_prob,ct,ma,True)
                    self.assertTrue((new_d[positive]>=old_d[positive]).all())
                    np.testing.assert_array_equal(new_alarm[~positive],old_alarm[~positive])
                    self.assertGreaterEqual(new['aic'],old['aic'])
                    improved += int((new_d[positive]>old_d[positive]).sum())
                    for dtype in (np.float32,np.float64):
                        area = stats.area[:,ti].astype(dtype)
                        keep = ~suppressed_by_gates(stats.cls_prob,area,ct,ma,True)
                        np.testing.assert_array_equal(np.where(keep,area,0.)>=FPR_AREA_THRESHOLD,new_alarm)
                    actual = aic_from_stats(stats,ti,ct,ma,None,keep_small_masks=True)
                    self.assertEqual({key:actual[key] for key in new},new)
        self.assertGreater(improved,0)

    def test_grid_optimization_matches_independent_masks_preserves_old_default_and_tie_order(self):
        stats,predictions,gt = self.fixture()
        classes = np.array([0.,.5,.9]); minimums = np.array([0.,.004,.02])
        expected = {}
        for policy in (False,True):
            best = {'aic':-1.}
            for ti,threshold in enumerate(stats.thresholds):
                for ct in classes:
                    for ma in minimums:
                        result,_,_ = self.direct_masks(predictions[:,ti],gt,stats.label,stats.cls_prob,ct,ma,policy,
                                                      kinds=stats.kind)
                        if result['aic']>best['aic']:
                            best = {**result,'threshold':float(threshold),'cls_threshold':float(ct),'min_area':float(ma)}
            expected[policy] = best
            self.assertEqual(tune_thresholds(stats,classes,minimums,None,keep_small_masks=policy),best)
        self.assertEqual(tune_thresholds(stats,classes,minimums,None),expected[False])
        self.assertGreater(expected[True]['aic'],expected[False]['aic'])
        tied = ValStats(np.array([.1,.9]),np.zeros((2,2)),np.zeros((2,2)),np.array([1,0]),np.zeros(2))
        for policy in (False,True):
            result = tune_thresholds(tied,classes,minimums,None,policy)
            self.assertEqual(set(result),{'aic','dice_pos','fpr_neg','threshold','cls_threshold','min_area'})
            self.assertEqual((result['threshold'],result['cls_threshold'],result['min_area']),(.1,0.,0.))


if __name__=='__main__':unittest.main()
