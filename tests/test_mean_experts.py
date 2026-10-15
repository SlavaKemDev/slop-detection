import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

from aic.model import build_model, mean_experts_enabled
from aic import train
from aic.roi import _validate_pair_architecture
from scripts.evaluate_final_experts import export_checkpoint
from scripts.evaluate_final_thresholds import frozen_model
from tests.test_forensic_fusion import TinyUnet


class MeanExpertsTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.options = dict(encoder="tu-maxvit_tiny_tf_512.in1k", encoder_weights=None, num_experts=2,
            encoder_normalization=True, forensic_fusion=True, decoder_channels=(64,32,16,8,8), img_size=16)
        patcher = mock.patch("aic.model.smp.Unet", side_effect=TinyUnet)
        patcher.start(); self.addCleanup(patcher.stop)
        downloads = mock.patch("aic.model.smp.encoders.hf_hub_download", side_effect=AssertionError("No downloads"))
        downloads.start(); self.addCleanup(downloads.stop)
        self.images = torch.randn(3,3,16,16)

    def test_probability_mean_matches_two_forced_references_and_runs_shared_modules_once(self):
        routed = build_model(**self.options).eval()
        with torch.no_grad():
            routed.extra_decoders[0].weight.add_(.03)
            routed.extra_segmentation_heads[0].bias.add_(1.7)
            routed.forensic_mix.weight.normal_(std=.02)
        averaged = build_model(**self.options, mean_experts=True).eval()
        averaged.load_state_dict(routed.state_dict(), strict=True)
        state_before = copy.deepcopy(averaged.state_dict())
        with torch.no_grad():
            ref0 = routed(self.images, expert_index=torch.zeros(3, dtype=torch.long), return_router=True)
            ref1 = routed(self.images, expert_index=torch.ones(3, dtype=torch.long), return_router=True)
        modules = dict(encoder=averaged.net.encoder, classifier=averaged.net.classification_head,
            router=averaged.router, forensic=averaged.forensic, mix=averaged.forensic_mix,
            decoder0=averaged.net.decoder, decoder1=averaged.extra_decoders[0],
            head0=averaged.net.segmentation_head, head1=averaged.extra_segmentation_heads[0])
        counts = {name:0 for name in modules}; handles=[]
        for name,module in modules.items():
            def count(module, inputs, result, name=name): counts[name] += 1
            handles.append(module.register_forward_hook(count))
        try:
            with torch.no_grad(): actual = averaged(self.images, return_router=True)
        finally:
            for handle in handles: handle.remove()
        expected = (ref0[0].float().sigmoid()+ref1[0].float().sigmoid())*.5
        torch.testing.assert_close(actual[0].sigmoid(), expected, rtol=1e-6, atol=1e-7)
        self.assertEqual(actual[0].dtype, torch.float32)
        torch.testing.assert_close(actual[1], ref0[1], rtol=0, atol=0)
        torch.testing.assert_close(actual[2], ref0[2], rtol=0, atol=0)
        self.assertEqual(counts, {name:1 for name in modules})
        for key,value in averaged.state_dict().items():
            self.assertTrue(torch.equal(value, state_before[key]))
            self.assertNotEqual(value.data_ptr(), routed.state_dict()[key].data_ptr())

    def test_default_false_state_and_forward_are_exact_and_true_forbids_training_forced_and_nonfinite(self):
        torch.manual_seed(7); default = build_model(**self.options).eval()
        torch.manual_seed(7); explicit = build_model(**self.options, mean_experts=False).eval()
        self.assertEqual(set(default.state_dict()), set(explicit.state_dict()))
        with torch.no_grad():
            for a,b in zip(default(self.images), explicit(self.images)): self.assertTrue(torch.equal(a,b))
        averaged = build_model(**self.options, mean_experts=True)
        with self.assertRaisesRegex(ValueError, "inference-only"): averaged(self.images)
        averaged.eval()
        with self.assertRaisesRegex(ValueError, "forced"): averaged(self.images, expert_index=torch.zeros(3,dtype=torch.long))
        with torch.no_grad(): averaged.extra_segmentation_heads[0].bias.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "Non-finite"): averaged(self.images)
        for saturated in (float("inf"),-float("inf")):
            with torch.no_grad():
                averaged.extra_segmentation_heads[0].bias.fill_(saturated)
                mask,_ = averaged(self.images)
            self.assertTrue(torch.isfinite(mask).all())
        for flag in (1, None, "true", np.bool_(True)):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError,"bool"): build_model(**self.options, mean_experts=flag)
        for change in (dict(num_experts=1),dict(forensic_fusion=False),dict(decoder="fpn"),dict(use_forensic_stem=False)):
            with self.subTest(change=change), self.assertRaises(ValueError): build_model(**{**self.options,**change},mean_experts=True)

    def test_export_and_frozen_builder_restore_probability_mean_and_reject_calibrated_policy(self):
        saved = dict(encoder=self.options["encoder"],decoder="unet",size=16,no_forensic_stem=False,
            num_experts=2,forensic_fusion=True,encoder_normalization=True,decoder_channels=[64,32,16,8,8])
        model = build_model(**self.options).eval()
        parent = dict(args=saved,ema=model.state_dict(),model={},manifest_sha256="synthetic",epoch=6)
        best = dict(threshold=.5,cls_threshold=.9,min_area=0.,aic=.8)
        exported = export_checkpoint(parent,"probmean05",best,dict(keep_small_masks=True))
        self.assertTrue(exported["args"]["mean_experts"]); self.assertEqual(exported["args"]["num_experts"],2)
        restored = frozen_model(exported,exported["model"],"cpu")
        self.assertTrue(restored.mean_experts); self.assertFalse(restored.training)
        self.assertNotIn("mean_experts",parent["args"])
        self.assertIsNone(exported["ema"])
        for bad in (dict(threshold_expert0=.5),dict(threshold_expert0=.5,threshold_expert1=.6)):
            with self.assertRaisesRegex(ValueError,"scalar"): mean_experts_enabled(exported["args"],bad)
        with self.assertRaisesRegex(ValueError,"explicit"): export_checkpoint(parent,"probmean05",best,{})
        with self.assertRaisesRegex(ValueError,"Missing ROI"): _validate_pair_architecture(None,448,False)

    def test_training_rejects_dense_checkpoint_for_resume_and_initialization_before_updates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            index=root/"index.csv"
            pd.DataFrame([dict(img_path=f"unused{i}.png",mask_path="",label=i%2,source="ps",recompress=0,
                group=f"g{i}",split="train" if i<4 else "val",stage="stage1" if i<2 else "stage2",kind="src_neg",area_frac=0.)
                for i in range(6)]).to_csv(index,index=False)
            checkpoint=root/"dense.pth"
            torch.save(dict(args=dict(mean_experts=True)),checkpoint)
            for flag in ("--resume","--init-from"):
                command=["train","--data",str(root),"--index",str(index),"--prepared-index","--native-val",
                    "--encoder-weights","none","--size","16","--batch-size","1","--num-workers","0",
                    "--out",str(root/flag.removeprefix("--")),flag,str(checkpoint)]
                with mock.patch("sys.argv",command),mock.patch("torch.cuda.is_available",return_value=False), \
                        mock.patch.object(train,"train_one_epoch") as epoch, \
                        mock.patch.object(torch.optim.AdamW,"load_state_dict") as load, \
                        self.assertRaisesRegex(ValueError,"inference-only"):
                    train.main()
                epoch.assert_not_called();load.assert_not_called()


if __name__ == "__main__": unittest.main()
