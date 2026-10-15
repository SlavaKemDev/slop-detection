import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from aic.engine import ValStats
from scripts.evaluate_final_thresholds import (CLASS_THRESHOLDS, TAIL, evaluate_policies,
    export_checkpoint, frozen_model, main, validate_parent)
from tests.test_trained_roi import bundle_fixture


class FinalThresholdTest(unittest.TestCase):
    def last_roi(self):
        parent=bundle_fixture()
        metrics=dict(aic=.75,dice_pos=.6,fpr_neg=0.,threshold=.9,cls_threshold=0.,min_area=0.)
        history=[dict(epoch=i,aic=.9 if i==1 else .75) for i in range(1,7)]
        history[-1].update(metrics)
        parent.update(epoch=6,best=metrics,history=copy.deepcopy(history),
                      model={'weight':torch.tensor([1.])},ema={'weight':torch.tensor([2.])})
        parent['args']['seed']=42
        return parent,history

    def parent(self):
        return dict(args=dict(encoder="timm-efficientnet-b4", decoder="unet", size=768,
            no_forensic_stem=False, prepared_index=True, native_val=True, epochs=2, seed=42),
            epoch=1, best=dict(aic=.7, threshold=.95, cls_threshold=.2, min_area=0.),
            manifest_sha256="fixed-manifest", amp_dtype="bfloat16")

    def test_fixed_grid_and_policies_match_independent_row_objective(self):
        self.assertEqual(TAIL.tolist(), [.95, .975, .99, .995, .999])
        self.assertEqual(len(CLASS_THRESHOLDS), 13)
        rng = np.random.default_rng(42)
        thresholds = np.unique(np.append(TAIL, .9))
        labels = np.array([1, 1, 1, 0, 0, 0, 0])
        dice = rng.uniform(.1, .9, (7, 6))
        area = rng.uniform(0, .025, (7, 6))
        cls = np.array([.4, .8, 1., .01, .1, .6, .99])
        stats = ValStats(thresholds, dice, area, labels, cls, np.array(["src_neg"] * 7))
        saved = dict(threshold=.9, cls_threshold=.35, min_area=.004)

        def independent(ti, ct, ma):
            kept = (cls >= ct) & (area[:, ti] >= ma)
            d = np.mean((dice[:, ti] * kept)[labels == 1])
            f = np.mean(((area[:, ti] * kept) >= .01)[labels == 0])
            return float(2 * d * (1-f) / (d + 1-f)), float(d), float(f)

        result = evaluate_policies(stats, saved)
        reference = independent(0, saved["cls_threshold"], saved["min_area"])
        self.assertEqual(result["reference"]["aic"], reference[0])
        for ti, record in enumerate(result["per_threshold"]):
            expected = max([(independent(ti, ct, 0.), float(ct)) for ct in CLASS_THRESHOLDS], key=lambda x: x[0][0])
            self.assertEqual(record["threshold"], thresholds[ti])
            self.assertEqual(record["cls_threshold"], expected[1])
            for key, value in zip(("aic", "dice_pos", "fpr_neg"), expected[0]):
                self.assertEqual(record[key], value)
        self.assertEqual(result["best"]["aic"], max(reference[0], result["tuned_best"]["aic"]))
        self.assertEqual(result["delta_aic_same_pass"], result["best"]["aic"] - reference[0])
        with self.assertRaisesRegex(ValueError, "exact saved"):
            evaluate_policies(stats, {**saved, "threshold": .8})

    def test_saved_min_area_control_is_preserved_and_ties_keep_first(self):
        stats = ValStats(TAIL, np.tile([[.8], [.9], [0.]], (1, 5)),
                         np.tile([[.1], [.1], [.015]], (1, 5)), np.array([1, 1, 0]), np.ones(3))
        saved = dict(threshold=.95, cls_threshold=0., min_area=.02)
        result = evaluate_policies(stats, saved)
        self.assertEqual(result["best"], result["reference"])
        self.assertGreater(result["reference"]["aic"], result["tuned_best"]["aic"])
        self.assertEqual(result["tuned_best"]["threshold"], .95)
        self.assertEqual(result["tuned_best"]["cls_threshold"], 0.)

    def test_small_mask_policy_rescues_positive_and_preserves_reference_and_export(self):
        stats = ValStats(TAIL, np.tile([[.9], [.8], [0.]], (1, 5)),
                         np.tile([[.005], [.2], [.2]], (1, 5)), np.array([1, 1, 0]),
                         np.array([.1, .8, .1]))
        saved = dict(threshold=.95, cls_threshold=.5, min_area=0.)
        legacy = evaluate_policies(stats, saved)
        result = evaluate_policies(stats, saved, keep_small_masks=True)
        self.assertEqual(result["reference"], legacy["reference"])
        self.assertEqual(result["policy_reference"]["fpr_neg"], result["reference"]["fpr_neg"])
        self.assertAlmostEqual(result["policy_reference"]["dice_pos"], .85)
        self.assertGreater(result["best"]["aic"], legacy["best"]["aic"])
        parent = self.parent()
        exported = export_checkpoint(parent, {"w": torch.tensor([1.])}, result["best"],
                                     dict(recipe="single_small_mask_class_gate", keep_small_masks=True))
        self.assertIs(exported["args"]["keep_small_masks"], True)
        self.assertNotIn("keep_small_masks", parent["args"])
        with self.assertRaisesRegex(ValueError, "bool"):
            export_checkpoint(parent, {}, {}, dict(keep_small_masks="true"))
        with self.assertRaisesRegex(ValueError, "bool"):
            evaluate_policies(stats, saved, keep_small_masks=1)

    def test_completed_best_native_manifest_and_policy_guards(self):
        parent = self.parent()
        history = [dict(epoch=1, aic=.7), dict(epoch=2, aic=.6)]
        validate_parent(parent, history=history)
        for key, value in [("prepared_index", False), ("native_val", False), ("num_experts", 2),
                           ("limit_train", 4), ("limit_val", 4), ("epochs", True),
                           ("keep_small_masks", True), ("keep_small_masks", "yes")]:
            bad = copy.deepcopy(parent)
            bad["args"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_parent(bad, history=history)
        for key, value in [("threshold", float("nan")), ("cls_threshold", "0"),
                           ("min_area", True), ("aic", float("inf")), ("threshold_expert0", .9)]:
            bad = {**parent, "best": {**parent["best"], key: value}}
            with self.subTest(policy=key), self.assertRaises(ValueError):
                validate_parent(bad, history=history)
        for bad, records in [({**parent, "manifest_sha256": ""}, history),
                             (parent, history[:1]), ({**parent, "epoch": 2}, history),
                             (parent, [history[0], dict(epoch=2, aic=float("nan"))])]:
            with self.subTest(parent=bad), self.assertRaises(ValueError):
                validate_parent(bad, history=records)

    def test_known_completed_soup_provenance_and_stripped_anchor_export(self):
        parent = self.parent()
        metadata = dict(recipe="single_weight_soup05", alpha=.5, manifest_sha256=parent["manifest_sha256"],
                        parent_a_epoch=parent["epoch"], parent_a_sha256="a" * 64, parent_b_sha256="b" * 64)
        parent.update(posthoc=metadata, ema=None, optimizer={"state": "not deployment"}, history=["unused"])
        summary = {**metadata, "best": parent["best"], "comet_url": "offline"}
        validate_parent(parent, summary=summary)
        for bad_parent, bad_summary in [({**parent, "posthoc": {**metadata, "recipe": "unknown"}}, summary),
                                        (parent, None), (parent, {**summary, "alpha": .75}),
                                        (parent, {**summary, "best": {**parent["best"], "aic": .8}})]:
            with self.assertRaisesRegex(ValueError, "completed fixed soup"):
                validate_parent(bad_parent, summary=bad_summary)
        state = {"weight": torch.tensor([2.])}
        calibration = dict(recipe="single_threshold_tail", source_state="model", parent_posthoc=metadata,
                           epoch_semantics="parent_anchor_only; no trained epoch")
        result = export_checkpoint(parent, state, parent["best"], calibration)
        self.assertIs(result["model"], state)
        self.assertIsNone(result["ema"])
        self.assertEqual(result["epoch"], parent["epoch"])
        self.assertEqual(result["posthoc"], calibration)
        self.assertEqual(result["args"], parent["args"])
        self.assertIsNot(result["args"], parent["args"])
        self.assertFalse(set(result) & {"optimizer", "scheduler", "scaler", "history"})

    def test_builder_replays_legacy_and_maxvit_geometry_without_downloads(self):
        for geometry in ({}, dict(encoder="tu-maxvit_tiny_tf_512.in1k", size=576, channels_last=True,
                                  encoder_normalization=True, forensic_fusion=True, decoder_channels=[64, 32, 16, 8, 8])):
            parent = self.parent()
            parent["args"].update(geometry)
            state = {"weight": torch.tensor([1.])}
            with mock.patch("scripts.evaluate_final_thresholds.build_model") as build:
                model = build.return_value
                model.to.return_value = model
                model.eval.return_value = model
                self.assertIs(frozen_model(parent, state, "cpu"), model)
                saved, kwargs = parent["args"], build.call_args.kwargs
                self.assertIsNone(kwargs["encoder_weights"])
                self.assertEqual(kwargs["encoder"], saved["encoder"])
                self.assertEqual(kwargs["num_experts"], 1)
                self.assertEqual(kwargs["use_forensic_stem"], True)
                self.assertEqual(kwargs["img_size"], saved["size"] if geometry else None)
                self.assertEqual(kwargs["encoder_normalization"], bool(geometry))
                self.assertEqual(kwargs["forensic_fusion"], bool(geometry))
                self.assertEqual(kwargs["decoder_channels"], tuple(saved.get("decoder_channels", [256, 128, 64, 32, 16])))
                model.load_state_dict.assert_called_once_with(state, strict=True)
                if geometry:
                    self.assertEqual(model.to.call_args.kwargs, {"memory_format": torch.channels_last})

    def test_existing_output_rejected_before_weights_or_auth(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ["evaluate_final_thresholds", "--checkpoint", "unused", "--index", "unused",
                    "--data", "unused", "--out", directory]
            with mock.patch("sys.argv", argv), mock.patch("scripts.evaluate_final_thresholds.torch.load") as load, \
                    self.assertRaisesRegex(FileExistsError, "fresh"):
                main()
            load.assert_not_called()

    def test_mocked_run_exports_exact_source_and_pickle_free_bootstrap_stats(self):
        parent = self.parent()
        parent.update(model={"weight": torch.tensor([1.])}, ema={"weight": torch.tensor([2.])})
        val = pd.DataFrame(dict(group=["scene-a", "scene-a"], img_path=["edited.jpg", "clean.jpg"],
                                kind=["positive", "src_neg"]))
        stats = ValStats(TAIL, np.tile([[.7], [0.]], (1, 5)),
                         np.tile([[.1], [0.]], (1, 5)), np.array([1, 0]), np.ones(2))
        for source, keep_small_masks, mismatch in (("ema", False, False), ("model", False, False),
                                                  ("ema", True, False), ("ema", True, True)):
            checkpoint = copy.deepcopy(parent)
            if source == "model":
                checkpoint["ema"] = None
            thresholds = np.unique(np.r_[np.round(np.arange(.05, .96, .05), 3), TAIL]) if keep_small_masks else TAIL
            case_stats = ValStats(thresholds, np.tile([[.7], [0.]], (1, len(thresholds))),
                                 np.tile([[.1], [0.]], (1, len(thresholds))), np.array([1, 0]), np.ones(2))
            if keep_small_masks and not mismatch:
                checkpoint["best"]["aic"] = 2 * .7 / (1 + .7)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "best.pth"
                path.write_bytes(b"synthetic header only, torch.load mocked")
                (root / "history.json").write_text(json.dumps([dict(epoch=1, aic=checkpoint["best"]["aic"]), dict(epoch=2, aic=.6)]))
                argv = ["evaluate_final_thresholds", "--checkpoint", str(path), "--index", "unused",
                        "--data", "unused", "--out", str(root / "tail")]
                if keep_small_masks:
                    argv.append("--keep-small-masks")
                sdk = mock.MagicMock()
                sdk.Experiment.return_value.url = "offline-mocked-run"
                sdk.Experiment.return_value.get_key.return_value = "offline-key"
                with mock.patch("sys.argv", argv), mock.patch.dict("sys.modules", comet_ml=sdk), \
                        mock.patch.dict("os.environ", COMET_API_KEY="synthetic", COMET_WORKSPACE="synthetic"), \
                        mock.patch("scripts.evaluate_final_thresholds.torch.load", return_value=checkpoint), \
                        mock.patch("scripts.evaluate_final_thresholds.final_validation", return_value=val), \
                        mock.patch("scripts.evaluate_final_thresholds.make_source"), \
                        mock.patch("scripts.evaluate_final_thresholds.ManipulationDataset"), \
                        mock.patch("scripts.evaluate_final_thresholds.DataLoader"), \
                        mock.patch("scripts.evaluate_final_thresholds.frozen_model") as builder, \
                        mock.patch("scripts.evaluate_final_thresholds.collect_val_stats", return_value=case_stats) as collect, \
                        mock.patch("builtins.print"):
                    if mismatch:
                        with self.assertRaisesRegex(ValueError, "reference"):
                            main()
                    else:
                        main()
                if mismatch:
                    self.assertFalse((root / "tail/best.pth").exists())
                    sdk.Experiment.return_value.end.assert_called_once()
                    continue
                self.assertIs(builder.call_args.args[1], checkpoint[source])
                self.assertTrue(collect.call_args.kwargs["native_masks"])
                np.testing.assert_array_equal(collect.call_args.args[3], thresholds)
                exported = torch.load(root / "tail/best.pth", weights_only=False)
                self.assertTrue(torch.equal(exported["model"]["weight"], checkpoint[source]["weight"]))
                self.assertIsNone(exported["ema"])
                self.assertEqual(exported["args"].get("keep_small_masks", False), keep_small_masks)
                self.assertEqual("keep_small_masks" in exported["args"], keep_small_masks)
                self.assertEqual(exported["posthoc"]["source_state"], source)
                self.assertEqual(len(exported["posthoc"]["parent_checkpoint_sha256"]), 64)
                with np.load(root / "tail/validation_stats.npz", allow_pickle=False) as arrays:
                    for key in ("thresholds", "dice", "area", "label", "cls_prob"):
                        np.testing.assert_array_equal(arrays[key], getattr(case_stats, key))
                    np.testing.assert_array_equal(arrays["group"], val["group"])
                    np.testing.assert_array_equal(arrays["img_path"], val["img_path"])
                self.assertTrue(all((root / "tail" / name).is_file() for name in
                                     ("best.json", "summary.json", "comet.json", "split.json")))
                sdk.Experiment.return_value.end.assert_called_once()

    def test_completed_last_endpoint_requires_explicit_scope_and_preserves_best_guard(self):
        parent,history=self.last_roi()
        with self.assertRaisesRegex(ValueError,'actual best'):
            validate_parent(parent,history=history,allow_advanced=True)
        validate_parent(parent,history=history,allow_advanced=True,completed_last=True)
        for advanced in (False,):
            with self.assertRaises(ValueError):
                validate_parent(parent,history=history,allow_advanced=advanced,completed_last=True)
        with tempfile.TemporaryDirectory() as tmp:
            command=['calibrate','--checkpoint','unused','--index','unused','--data','unused',
                     '--out',str(Path(tmp)/'fresh'),'--completed-last']
            with mock.patch('sys.argv',command),mock.patch('scripts.evaluate_final_thresholds.torch.load') as load, \
                    self.assertRaisesRegex(ValueError,'requires --keep-small-masks'):main()
            load.assert_not_called()

    def test_completed_last_rejects_incomplete_or_mismatched_endpoint_provenance(self):
        parent,history=self.last_roi()
        cases=[]
        for key,value in [('epoch',5),('ema',None),('posthoc',{'recipe':'unknown'}),('manifest_sha256','wrong')]:
            bad=copy.deepcopy(parent);bad[key]=value;cases.append((key,bad,history))
        for key,value in [('epochs',5),('keep_small_masks',True)]:
            bad=copy.deepcopy(parent);bad['args'][key]=value;cases.append((key,bad,history))
        for kind in ('stored-short','adjacent-short','stored-aic','adjacent-nan','missing-epoch','last-dice','best-dice'):
            bad=copy.deepcopy(parent);rows=copy.deepcopy(history)
            if kind=='stored-short':bad['history']=bad['history'][:-1]
            if kind=='adjacent-short':rows=rows[:-1]
            if kind=='stored-aic':bad['history'][2]['aic']=.4
            if kind=='adjacent-nan':rows[1]['aic']=float('nan')
            if kind=='missing-epoch':bad['history'][1].pop('epoch')
            if kind=='last-dice':rows[-1]['dice_pos']=.5
            if kind=='best-dice':bad['best']['dice_pos']=.5
            cases.append((kind,bad,rows))
        plain=self.parent();plain['args']['epochs']=6;plain.update(epoch=6,ema={'w':torch.tensor(1.)})
        cases.append(('non-roi',plain,history))
        for kind,bad,rows in cases:
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                validate_parent(bad,history=rows,allow_advanced=True,completed_last=True)

    def test_completed_last_mocked_run_exports_ema_anchor_and_previous_best_metadata(self):
        parent,history=self.last_roi()
        n=2353;labels=np.r_[np.ones(1921),np.zeros(432)]
        val=pd.DataFrame(dict(group=[f'scene{i%156}' for i in range(n)],img_path=[f'val{i}.png' for i in range(n)],
                             kind=['stage2_pos']*1921+['src_neg']*432))
        thresholds=np.unique(np.r_[np.round(np.arange(.05,.96,.05),3),TAIL])
        stats=ValStats(thresholds,np.outer(labels,np.full(len(thresholds),.6)),
                       np.outer(labels,np.full(len(thresholds),.005)),labels,np.ones(n))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);path=root/'last.pth';path.write_bytes(b'synthetic header; load mocked')
            (root/'history.json').write_text(json.dumps(history))
            command=['calibrate','--checkpoint',str(path),'--index','unused','--data','unused',
                     '--out',str(root/'out'),'--keep-small-masks','--completed-last']
            sdk=mock.MagicMock();sdk.Experiment.return_value.url='offline';sdk.Experiment.return_value.get_key.return_value='fixture'
            with mock.patch('sys.argv',command),mock.patch.dict('sys.modules',comet_ml=sdk), \
                    mock.patch.dict('os.environ',COMET_API_KEY='synthetic',COMET_WORKSPACE='synthetic'), \
                    mock.patch('scripts.evaluate_final_thresholds.torch.load',return_value=parent), \
                    mock.patch('scripts.evaluate_final_thresholds.final_validation',return_value=val), \
                    mock.patch('scripts.evaluate_final_thresholds.make_source'), \
                    mock.patch('scripts.evaluate_final_thresholds.ManipulationDataset'), \
                    mock.patch('scripts.evaluate_final_thresholds.DataLoader'), \
                    mock.patch('scripts.evaluate_final_thresholds.frozen_model') as build, \
                    mock.patch('scripts.evaluate_final_thresholds.load_roi_coarse'), \
                    mock.patch('scripts.evaluate_final_thresholds.collect_val_stats',return_value=stats) as collect, \
                    mock.patch('builtins.print'):main()
            self.assertIs(build.call_args.args[1],parent['ema'])
            self.assertIn('native_predict',collect.call_args.kwargs)
            exported=torch.load(root/'out/best.pth',weights_only=False)
            self.assertEqual(exported['epoch'],6)
            self.assertEqual(exported['posthoc']['anchor_semantics'],'completed_last_epoch')
            self.assertEqual(exported['posthoc']['previous_best_epoch'],1)
            self.assertEqual(exported['posthoc']['previous_best_aic'],.9)
            self.assertEqual(exported['posthoc']['source_state'],'ema')
            torch.testing.assert_close(exported['model']['weight'],parent['ema']['weight'],rtol=0,atol=0)
            self.assertEqual(json.loads((root/'out/summary.json').read_text())['anchor_semantics'],'completed_last_epoch')
            sdk.Experiment.return_value.set_name.assert_called_once_with(root.name+'-last6-small-mask-gate')


if __name__ == "__main__":
    unittest.main()
