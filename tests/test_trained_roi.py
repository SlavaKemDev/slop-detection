import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
import torch

from aic.data import IMAGENET_MEAN, IMAGENET_STD
from aic.roi import (DUAL_ROI_POLICY, ROI_MANIFEST_SHA256, ROI_POLICY,
                     create_roi_coarse_payload, infer_native_roi_pair, load_roi_coarse,
                     roi_enabled, select_roi_window, validate_roi_bundle)
from scripts import evaluate_final_thresholds as calibration


def parent_fixture():
    args = dict(encoder="tu-maxvit_tiny_tf_512.in1k", decoder="unet", size=448,
                no_forensic_stem=False, num_experts=1, encoder_normalization=True,
                forensic_fusion=True, decoder_channels=[64, 32, 16, 8, 8],
                native_crop=False, prepared_index=True, native_val=True, epochs=6,
                encoder_weights="imagenet", positive_only_dice=True, channels_last=True,
                v5_core_loss=False, limit_train=None, limit_val=None, init_from=None,
                init_from_ema=False)
    history = [dict(epoch=i, aic=score) for i, score in enumerate((.2, .3, .5, .4, .3, .2), 1)]
    ema = dict(weight=torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2),
               bias=torch.tensor([.1]))
    parent = dict(args=args, epoch=3, best=dict(aic=.5, threshold=.95, cls_threshold=.2, min_area=0.),
                  model={key: value + 1 for key, value in ema.items()}, ema=ema,
                  manifest_sha256=ROI_MANIFEST_SHA256, amp_dtype="bfloat16")
    return parent, history


def bundle_fixture():
    parent, history = parent_fixture()
    payload = create_roi_coarse_payload(parent, history, "a" * 64)
    fine_args = {**parent["args"], "size": 384, "native_crop": True, "roi_policy": dict(DUAL_ROI_POLICY)}
    return dict(args=fine_args, roi_coarse=payload, manifest_sha256=ROI_MANIFEST_SHA256,
                amp_dtype="bfloat16")


def warm_parent_fixture():
    parent, history = parent_fixture()
    parent["args"].update(roi_warm_start=True, encoder_weights="none",
                          init_from="base576/best.pth", init_from_ema=True)
    parent["initialization"] = dict(recipe="maxvit576_ema_to_roi", parent_epoch=12, parent_epochs=16,
        source_state="ema", source_size=576, target_size=448, resized_bias_tables=22,
        manifest_sha256=ROI_MANIFEST_SHA256, parent_checkpoint_sha256="b" * 64,
        validation_semantics="geometry_changed_no_parent_AIC_replay")
    return parent, history


class TrainedRoiTest(unittest.TestCase):
    def test_small_mask_advanced_parent_guards_allow_only_completed_scalar_moe_or_dual_roi(self):
        parent, history = parent_fixture()
        parent['args'].update(num_experts=2, size=576)
        with self.assertRaises(ValueError): calibration.validate_parent(parent, history=history)
        calibration.validate_parent(parent, history=history, allow_advanced=True)
        for bad, rows in ((parent, history[:-1]),
                ({**parent, 'manifest_sha256':'wrong'}, history),
                ({**parent, 'best':{**parent['best'], 'threshold_expert0':.5}}, history),
                ({**parent, 'posthoc':{'recipe':'unknown'}}, history),
                ({**parent, 'args':{**parent['args'], 'keep_small_masks':True}}, history)):
            with self.subTest(bad=bad.keys()),self.assertRaises(ValueError):
                calibration.validate_parent(bad,history=rows,allow_advanced=True)
        with patch.object(calibration,'build_model') as build:
            model=build.return_value;model.to.return_value=model;model.eval.return_value=model
            calibration.frozen_model(parent,parent['ema'],'cpu')
            self.assertEqual(build.call_args.kwargs['num_experts'],2)
            model.load_state_dict.assert_called_once_with(parent['ema'],strict=True)
        malformed={**parent,'args':{**parent['args'],'num_experts':1,'roi_policy':dict(ROI_POLICY)}}
        with self.assertRaises(ValueError):
            calibration.validate_parent(malformed,history=history,allow_advanced=True)

    def test_small_mask_dual_roi_calibration_uses_two_passes_and_exports_self_contained_warm_or_cold_bundle(self):
        class Pass(torch.nn.Conv2d):
            num_experts=1
            def __init__(self,size):super().__init__(3,1,2);self.size=size;self.calls=[]
            def forward(self,image):
                self.calls.append(image.shape[-1])
                if image.shape[-1]!=self.size:raise AssertionError('Unexpected full-frame B forward')
                return super().forward(image),image.new_full((len(image),1),6. if self.size==448 else -20.)
        class Loader(list):pass
        rgb=[np.full((17,23,3),255,np.uint8),np.zeros((17,23,3),np.uint8)]
        loader=Loader([dict(image=object(),mask=object(),index=torch.tensor([0,1]),label=torch.tensor([1.,0.]))])
        loader.dataset=SimpleNamespace(_load_image=lambda i:rgb[i],
            _load_mask=lambda i,shape:np.full(shape,1-i,np.uint8))
        val=pd.DataFrame(dict(group=['heldout','heldout'],img_path=['edit.png','clean.png'],kind=['stage2_pos','src_neg']))
        for warm in (False,True):
            with self.subTest(warm=warm),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)
                a,history=warm_parent_fixture() if warm else parent_fixture()
                payload=create_roi_coarse_payload(a,history,'a'*64)
                args={**a['args'],'size':384,'native_crop':True,'roi_policy':dict(DUAL_ROI_POLICY),'seed':42}
                b=dict(args=args,roi_coarse=payload,model=a['model'],ema=a['ema'],epoch=3,
                    manifest_sha256=ROI_MANIFEST_SHA256,amp_dtype='bfloat16',best={**a['best'],'aic':1.})
                if warm:b['initialization']={**a['initialization'],'target_size':384}
                history=[{**row,'aic':1. if row['epoch']==3 else row['aic']} for row in history]
                with self.assertRaisesRegex(ValueError,'ROI checkpoints'):
                    calibration.validate_parent(b,history=history)
                calibration.validate_parent(b,history=history,allow_advanced=True)
                bad=copy.deepcopy(b);bad['roi_coarse']['source_checkpoint_sha256']='bad'
                with self.assertRaises(ValueError):calibration.validate_parent(bad,history=history,allow_advanced=True)
                path=root/'best.pth';torch.save(b,path)
                (root/'history.json').write_text(json.dumps(history))
                sdk=MagicMock();sdk.Experiment.return_value.url='offline';sdk.Experiment.return_value.get_key.return_value='fixture'
                fine,coarse=Pass(384),Pass(448)
                command=['calibrate','--checkpoint',str(path),'--index','unused','--data','unused',
                    '--out',str(root/'out'),'--keep-small-masks']
                with patch.object(sys,'argv',command),patch.dict(sys.modules,comet_ml=sdk), \
                        patch.object(calibration.os,'environ',{'COMET_API_KEY':'fixture','COMET_WORKSPACE':'fixture'}), \
                        patch.object(calibration.torch.cuda,'is_available',return_value=False), \
                        patch.object(calibration,'final_validation',return_value=val), \
                        patch.object(calibration,'make_source'),patch.object(calibration,'ManipulationDataset'), \
                        patch.object(calibration,'DataLoader',return_value=loader), \
                        patch.object(calibration,'build_model',return_value=fine), \
                        patch('aic.model.build_model',return_value=coarse),patch('builtins.print'):
                    calibration.main()
                self.assertEqual(fine.calls,[384,384]);self.assertEqual(coarse.calls,[448,448])
                exported=torch.load(root/'out/best.pth',map_location='cpu',weights_only=False)
                self.assertIsNone(exported['ema']);self.assertTrue(exported['args']['keep_small_masks'])
                self.assertEqual(exported.get('initialization'),b.get('initialization'))
                self.assertEqual(validate_roi_bundle(exported)['source_checkpoint_sha256'],'a'*64)
                torch.testing.assert_close(exported['model']['bias'],b['ema']['bias'],rtol=0,atol=0)
                summary=json.loads((root/'out/summary.json').read_text())
                self.assertEqual(summary['num_experts'],1);self.assertEqual(summary['roi_policy'],DUAL_ROI_POLICY)
                self.assertEqual(summary['roi_coarse_source_sha256'],'a'*64)
                self.assertLess(abs(summary['reference_replay_delta_aic']),calibration.REFERENCE_REPLAY_TOLERANCE)
                with np.load(root/'out/validation_stats.npz',allow_pickle=False) as stats:
                    self.assertTrue(np.all(stats['cls_prob']>.99))  # A gate, while B's class probability is near zero.
                restored=Pass(448)
                with patch('aic.model.build_model',return_value=restored):
                    load_roi_coarse(exported['roi_coarse'],'cpu')
                with self.assertRaises(ValueError):
                    calibration.validate_parent(exported,history=history,allow_advanced=True)

    def test_warm_bundle_retains_same_base_ancestry_without_external_paths(self):
        parent, history = warm_parent_fixture()
        payload = create_roi_coarse_payload(parent, history, "a" * 64)
        fine_args = {**parent["args"], "size": 384, "native_crop": True,
                     "roi_policy": dict(DUAL_ROI_POLICY), "init_from": None, "init_from_ema": False}
        initialization = {**parent["initialization"], "target_size": 384}
        bundle = dict(args=fine_args, initialization=initialization, roi_coarse=payload,
                      manifest_sha256=ROI_MANIFEST_SHA256, amp_dtype="bfloat16")
        self.assertIs(validate_roi_bundle(bundle), payload)
        parent["initialization"]["parent_checkpoint_sha256"] = "c" * 64
        self.assertEqual(payload["initialization"]["parent_checkpoint_sha256"], "b" * 64)
        with self.assertRaisesRegex(ValueError, "same completed"):
            validate_roi_bundle({**bundle, "initialization": {**initialization, "parent_checkpoint_sha256": "d" * 64}})
        cold_args = {**fine_args, "roi_warm_start": False, "encoder_weights": "imagenet"}
        with self.assertRaisesRegex(ValueError, "recipes must agree"):
            validate_roi_bundle({**bundle, "args": cold_args, "initialization": None})

    def test_warm_conversion_provenance_cannot_disguise_an_unrelated_initializer(self):
        parent, history = warm_parent_fixture()
        for key, value in (("source_state", "model"), ("source_size", 512), ("target_size", 384),
                           ("parent_epochs", 15), ("parent_epoch", True), ("resized_bias_tables", 21),
                           ("manifest_sha256", "c" * 64), ("parent_checkpoint_sha256", "bad"),
                           ("validation_semantics", "same_parent_AIC"), ("recipe", "unknown")):
            bad = {**parent, "initialization": {**parent["initialization"], key: value}}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "warm recipe"):
                create_roi_coarse_payload(bad, history, "a" * 64)
        for key, value in (("roi_warm_start", False), ("encoder_weights", "imagenet")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                create_roi_coarse_payload({**parent, "args": {**parent["args"], key: value}}, history, "a" * 64)

    def test_fixed_policy_architecture_and_partial_bundle_guards(self):
        bundle = bundle_fixture()
        self.assertTrue(roi_enabled(bundle["args"]))
        self.assertIs(validate_roi_bundle(bundle), bundle["roi_coarse"])
        self.assertIsNone(validate_roi_bundle(dict(args={})))
        legacy = dict(encoder="timm-efficientnet-b4", decoder="unet", size=768,
                      no_forensic_stem=False, roi_policy=ROI_POLICY)
        self.assertIsNone(validate_roi_bundle(dict(args=legacy)))
        for key, value in (("size", 448), ("num_experts", 2), ("native_crop", False),
                           ("encoder_normalization", False), ("forensic_fusion", False),
                           ("decoder_channels", [256, 128, 64, 32, 16]), ("no_forensic_stem", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                roi_enabled({**bundle["args"], key: value})
        for bad in (dict(args=bundle["args"]), dict(args={}, roi_coarse=None),
                    {**bundle, "manifest_sha256": "b" * 64}, {**bundle, "amp_dtype": "float16"},
                    {**bundle, "args": {**bundle["args"], "roi_policy": {**DUAL_ROI_POLICY, "version": True}}}):
            with self.subTest(bad=bad.keys()), self.assertRaises(ValueError):
                validate_roi_bundle(bad)

    def test_payload_requires_completed_actual_best_ema_and_exact_recipe(self):
        parent, history = parent_fixture()
        cases = [(dict(parent, epoch=4), history), (parent, history[:-1]),
                 (dict(parent, ema=None), history), (dict(parent, posthoc={"recipe": "other"}), history),
                 (dict(parent, manifest_sha256="b" * 64), history),
                 (dict(parent, args={**parent["args"], "limit_train": 3}), history),
                 (dict(parent, args={**parent["args"], "init_from": "ancestor.pth"}), history),
                 (dict(parent, args={**parent["args"], "native_crop": True}), history),
                 (dict(parent, args={**parent["args"], "v5_core_loss": True}), history),
                 (dict(parent, args={**parent["args"], "encoder_weights": "none"}), history)]
        for candidate, candidate_history in cases:
            with self.subTest(candidate=candidate.keys()), self.assertRaises(ValueError):
                create_roi_coarse_payload(candidate, candidate_history, "a" * 64)
        for digest in ("", "a" * 63, "G" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                create_roi_coarse_payload(parent, history, digest)
        bad_state = {**parent["ema"], "bias": torch.tensor([float("inf")])}
        with self.assertRaisesRegex(ValueError, "finite CPU"):
            create_roi_coarse_payload(dict(parent, ema=bad_state), history, "a" * 64)
        self.assertTrue(torch.isfinite(parent["ema"]["bias"]).all())

    def test_payload_clones_selected_ema_once_and_is_self_contained_after_pickle(self):
        parent, history = parent_fixture()
        payload = create_roi_coarse_payload(parent, history, "a" * 64)
        self.assertIsNone(payload["ema"])
        self.assertEqual(payload["epoch_anchor"], 3)
        for key, value in payload["model"].items():
            torch.testing.assert_close(value, parent["ema"][key], rtol=0, atol=0)
            self.assertNotEqual(value.data_ptr(), parent["ema"][key].data_ptr())
            self.assertFalse(value.requires_grad)
        parent["ema"]["bias"].fill_(99)
        parent["args"]["decoder_channels"][0] = 99
        self.assertEqual(payload["args"]["decoder_channels"][0], 64)
        self.assertAlmostEqual(payload["model"]["bias"].item(), .1)
        buffer = io.BytesIO()
        bundle = bundle_fixture()
        bundle["roi_coarse"] = payload
        torch.save(bundle, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=False)
        self.assertIs(validate_roi_bundle(restored), restored["roi_coarse"])
        # No parent checkpoint path is needed after the two states are bundled.
        self.assertNotIn("checkpoint", payload)

    def test_tampered_payload_rejected_before_build_or_state_mutation(self):
        bundle = bundle_fixture()
        for key, value in (("epoch_anchor", 0), ("completed_epochs", 5),
                           ("source_checkpoint_sha256", "bad"), ("ema", {"not": "selected"}),
                           ("manifest_sha256", "b" * 64), ("model", {}), ("amp_dtype", "float32")):
            bad = copy.deepcopy(bundle)
            bad["roi_coarse"][key] = value
            with self.subTest(key=key), patch("aic.model.build_model") as build, self.assertRaises(ValueError):
                load_roi_coarse(bad["roi_coarse"], "cpu")
            build.assert_not_called()
        before = bundle["roi_coarse"]["model"]["weight"].clone()
        for _ in range(2):
            validate_roi_bundle(bundle)
        torch.testing.assert_close(bundle["roi_coarse"]["model"]["weight"], before, rtol=0, atol=0)

    def test_load_is_offline_frozen_separate_and_preserves_cpu_rng(self):
        payload = bundle_fixture()["roi_coarse"]
        def build(**kwargs):
            self.assertIsNone(kwargs["encoder_weights"])
            self.assertEqual(kwargs["img_size"], 448)
            self.assertEqual(kwargs["decoder_channels"], (64, 32, 16, 8, 8))
            torch.rand(3)
            return torch.nn.Conv2d(3, 1, 2)
        before = torch.random.get_rng_state().clone()
        with patch("aic.model.build_model", side_effect=build) as build_mock:
            model = load_roi_coarse(payload, "cpu")
        build_mock.assert_called_once()
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        torch.testing.assert_close(before, torch.random.get_rng_state(), rtol=0, atol=0)
        self.assertTrue(model.weight.is_contiguous(memory_format=torch.channels_last))
        torch.testing.assert_close(model.weight, payload["model"]["weight"], rtol=0, atol=0)
        self.assertNotEqual(model.weight.data_ptr(), payload["model"]["weight"].data_ptr())

    def test_native384_maxmass_window_matches_brute_force_and_small_images(self):
        prob = np.random.default_rng(42).random((386, 387), dtype=np.float32)
        sums = np.array([[prob[y:y+384, x:x+384].sum(dtype=np.float64)
                          for x in range(4)] for y in range(3)])
        top, left = np.unravel_index(sums.argmax(), sums.shape)
        self.assertEqual(select_roi_window(prob, 384), (top, left, 384, 384))
        self.assertEqual(select_roi_window(np.zeros((500, 700), np.float32), 384), (0, 0, 384, 384))
        self.assertEqual(select_roi_window(np.ones((23, 31), np.float32), 384), (0, 0, 23, 31))
        for value in (True, 0, -1, 384., None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_roi_window(prob, value)

    def test_pair_two_separate_calls_exact_original_pixels_and_global_a_gate(self):
        class Stub(torch.nn.Module):
            def __init__(self, coarse):
                super().__init__()
                self.inputs, self.coarse = [], coarse
            def forward(self, image):
                self.inputs.append(image.detach().clone())
                if len(self.inputs) > 1:
                    raise AssertionError("Each model must execute once")
                if self.coarse:
                    logits = torch.full((1, 1, 448, 448), -2.)
                    logits[:, :, 100:440, 150:440] = 2.
                    return logits, torch.tensor([[1.]])
                return torch.ones(1, 1, 384, 384), torch.tensor([[-20.]])
        rgb = np.random.default_rng(12).integers(0, 256, (650, 810, 3), dtype=np.uint8)
        for layout in (False, True):
            a, b = Stub(True), Stub(False)
            probability, cls = infer_native_roi_pair(a, b, rgb, "cpu", torch.bfloat16, layout)
            self.assertEqual(len(a.inputs), 1)
            self.assertEqual(len(b.inputs), 1)
            self.assertFalse(a.training or b.training)
            logits = torch.full((448, 448), -2.)
            logits[100:440, 150:440] = 2.
            coarse = cv2.resize(logits.sigmoid().numpy(), (810, 650), interpolation=cv2.INTER_LINEAR)
            top, left, h, w = select_roi_window(coarse, 384)
            for image, size, tensor in ((rgb, 448, a.inputs[0]),
                    (rgb[top:top+h, left:left+w], 384, b.inputs[0])):
                expected = (cv2.resize(image, (size, size)).astype(np.float32) / 255. - IMAGENET_MEAN) / IMAGENET_STD
                np.testing.assert_array_equal(tensor[0].numpy(), expected.transpose(2, 0, 1))
                self.assertEqual(tensor.is_contiguous(memory_format=torch.channels_last), layout)
            outside = np.ones(coarse.shape, bool)
            outside[top:top+h, left:left+w] = False
            np.testing.assert_array_equal(probability[outside], coarse[outside])
            np.testing.assert_allclose(probability[~outside], torch.sigmoid(torch.tensor(1.)).item(), rtol=1e-6)
            self.assertEqual(probability.dtype, np.float32)
            self.assertEqual(cls, torch.sigmoid(torch.tensor(1.)).item())

    def test_pair_finite_guard_and_small_image(self):
        class Constant(torch.nn.Module):
            def __init__(self, value=0., bad_output=None):
                super().__init__()
                self.value, self.bad_output, self.calls = value, bad_output, 0
            def forward(self, image):
                self.calls += 1
                mask, cls = torch.ones(1, 1, *image.shape[-2:]), torch.ones(1, 1)
                if self.bad_output == "mask":
                    mask[0, 0, 0, 0] = self.value
                elif self.bad_output == "cls":
                    cls[0, 0] = self.value
                return mask, cls
        rgb = np.zeros((17, 23, 3), np.uint8)
        a, b = Constant(), Constant()
        prob, cls = infer_native_roi_pair(a, b, rgb, "cpu", torch.float16, False)
        np.testing.assert_allclose(prob, torch.sigmoid(torch.tensor(1.)).item(), rtol=1e-6)
        self.assertEqual(prob.shape, (17, 23))
        for bad_pass in (0, 1):
            for output in ("mask", "cls"):
                for value in (float("nan"), float("inf"), -float("inf")):
                    models = [Constant(), Constant()]
                    models[bad_pass] = Constant(value, output)
                    with self.subTest(bad_pass=bad_pass, output=output, value=value), self.assertRaisesRegex(ValueError, "Non-finite"):
                        infer_native_roi_pair(*models, rgb, "cpu", torch.bfloat16, False)
                    self.assertEqual(models[0].calls, 1)
                    self.assertEqual(models[1].calls, bad_pass)
        with self.assertRaises(ValueError):
            infer_native_roi_pair(a, b, np.zeros((2, 3), np.uint8), "cpu", torch.float16, False)
        self.assertEqual((a.calls, b.calls), (1, 1))


if __name__ == "__main__":
    unittest.main()
