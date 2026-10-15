import unittest
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import torch

from aic.data import (DatasetConfig, IMAGENET_MEAN, IMAGENET_STD, ManipulationDataset,
                      native_training_crop)


class NativeCropTest(unittest.TestCase):
    def image(self, h=700, w=800):
        y, x = np.indices((h, w))
        return np.stack([y % 256, x % 256, (x + y) % 256], axis=-1).astype(np.uint8)

    def dataset(self, native=False, train=True):
        index = pd.DataFrame(dict(img_path=['synthetic'], mask_path=['synthetic-mask'],
                                  label=[1], expert=[1], recompress=[0]))
        data = ManipulationDataset(index, object(), config=DatasetConfig(size=384, train=train, native_crop=native))
        data._load_image = lambda i: self.image()
        data._load_mask = lambda i, shape: np.pad(np.ones((10, 10), np.uint8), ((650,40),(750,40)))
        data.augs = lambda **kw: kw
        return data

    def test_focused_native_pixels_jitter_and_clamping_keep_rgb_mask_alignment(self):
        image = self.image()
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[680, 780] = 1
        with mock.patch('aic.data.np.random.random', return_value=.1), \
                mock.patch('aic.data.np.random.randint', side_effect=[0,128,128]):
            rgb, gt = native_training_crop(image, mask)
        np.testing.assert_array_equal(rgb, image[316:700, 416:800])
        np.testing.assert_array_equal(gt, mask[316:700, 416:800])
        self.assertEqual(gt.sum(), 1)
        self.assertEqual(rgb.shape, (384,384,3))
        np.testing.assert_array_equal(image, self.image())

    def test_uniform_valid_window_can_exclude_positive_and_empty_gt_skips_focus_rng(self):
        image = self.image()
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[-1,-1] = 1
        with mock.patch('aic.data.np.random.random', return_value=.9), \
                mock.patch('aic.data.np.random.randint', side_effect=[0,0]):
            rgb, gt = native_training_crop(image, mask)
        np.testing.assert_array_equal(rgb, image[:384,:384])
        self.assertFalse(gt.any())
        with mock.patch('aic.data.np.random.random') as focus, \
                mock.patch('aic.data.np.random.randint', side_effect=[316,416]) as position:
            rgb, gt = native_training_crop(image, np.zeros_like(mask))
        focus.assert_not_called()
        self.assertEqual([c.args for c in position.call_args_list], [(317,),(417,)])
        np.testing.assert_array_equal(rgb, image[-384:,-384:])
        self.assertFalse(gt.any())

    def test_portrait_landscape_and_small_images_remain_aligned_without_padding(self):
        for h,w in ((200,800),(700,250),(17,23),(1,1)):
            image = self.image(h,w)
            mask = np.zeros((h,w),np.uint8)
            mask[-1,-1] = 1
            np.random.seed(42)
            for _ in range(12):
                rgb,gt = native_training_crop(image,mask)
                self.assertEqual(rgb.shape,(min(h,384),min(w,384),3))
                self.assertEqual(gt.shape,rgb.shape[:2])
                if gt.any():
                    y,x=np.nonzero(gt)
                    np.testing.assert_array_equal(rgb[y,x],image[-1:,-1:].reshape(1,3))

    def test_dataset_crops_before_resize_and_recomputes_label_after_all_augmentations(self):
        dataset = self.dataset(native=True)
        with mock.patch('aic.data.np.random.random', return_value=.9), \
                mock.patch('aic.data.np.random.randint', side_effect=[0,0]):
            row=dataset[0]
        expected=(self.image()[:384,:384].astype(np.float32)/255.-IMAGENET_MEAN)/IMAGENET_STD
        np.testing.assert_array_equal(row['image'].numpy(),expected.transpose(2,0,1))
        self.assertFalse(row['mask'].any())
        self.assertEqual(row['label'].item(),0)
        self.assertEqual(row['expert'].item(),-1)
        dataset.augs=lambda image,mask:dict(image=image,mask=np.zeros_like(mask))
        with mock.patch('aic.data.np.random.random', return_value=.1), \
                mock.patch('aic.data.np.random.randint', side_effect=[0,0,0]):
            row=dataset[0]
        self.assertEqual(row['label'].item(),0)
        self.assertEqual(row['expert'].item(),-1)

    def test_validation_rejects_native_crop_and_legacy_has_no_new_rng_calls(self):
        for cfg in (dict(size=384,train=False),dict(size=448,train=True)):
            with self.assertRaisesRegex(ValueError,'native_crop'):
                DatasetConfig(native_crop=True,**cfg)
        for train in (True,False):
            dataset=self.dataset(train=train)
            np.random.seed(91)
            before=np.random.get_state()
            with mock.patch('aic.data.native_training_crop',side_effect=AssertionError('No legacy/VAL crop')):
                row=dataset[0]
            after=np.random.get_state()
            self.assertEqual(before[0],after[0]);np.testing.assert_array_equal(before[1],after[1])
            self.assertEqual(before[2:],after[2:])
            resized=cv2.resize(self.image(),(384,384),interpolation=cv2.INTER_LINEAR)
            expected=(resized.astype(np.float32)/255.-IMAGENET_MEAN)/IMAGENET_STD
            np.testing.assert_array_equal(row['image'].numpy(),expected.transpose(2,0,1))
            self.assertEqual(row['label'].item(),1)
            self.assertEqual(row['expert'].item(),1)


if __name__=='__main__':
    unittest.main()
