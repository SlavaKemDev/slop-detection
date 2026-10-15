import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch

from aic import train
from aic.engine import cosine_scheduler_with_warmup


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Module()
        self.net.encoder = torch.nn.Linear(2, 3)
        self.decoder = torch.nn.Linear(3, 2)
        self.classifier = torch.nn.Linear(3, 1)
        self.forensic = torch.nn.Linear(2, 2)
        self.frozen = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.shared_encoder_weight = self.net.encoder.weight


class EncoderLrTest(unittest.TestCase):
    def test_default_optimizer_is_bitexact_old_order_groups_updates_and_state_reload(self):
        old_model, model = Tiny(), Tiny()
        model.load_state_dict(old_model.state_dict())
        old = torch.optim.AdamW(old_model.parameters(), lr=.002, weight_decay=.03)
        new = train.build_optimizer(model, .002, .03)
        self.assertEqual(len(new.param_groups), 1)
        self.assertEqual([id(p) for p in new.param_groups[0]["params"]], [id(p) for p in model.parameters()])
        for step in range(2):
            for left, right in zip(old_model.parameters(), model.parameters()):
                if left.requires_grad:
                    left.grad = torch.full_like(left, .1 * (step + 1))
                    right.grad = left.grad.clone()
            old.step()
            new.step()
        for a, b in zip(old_model.parameters(), model.parameters()):
            self.assertTrue(torch.equal(a, b))
        previous, current = old.state_dict(), new.state_dict()
        self.assertEqual(previous["param_groups"], current["param_groups"])
        for key in previous["state"]:
            for field in previous["state"][key]:
                self.assertTrue(torch.equal(previous["state"][key][field], current["state"][key][field]))
        restored = train.build_optimizer(model, .002, .03, 1.)
        restored.load_state_dict(previous)
        self.assertEqual(restored.state_dict()["param_groups"], previous["param_groups"])

    def test_scaled_groups_disjoint_cover_all_trainable_shared_parameters_once(self):
        model = Tiny()
        model.net.encoder.bias.requires_grad_(False)
        optimizer = train.build_optimizer(model, 2e-4, .01, .2)
        rest, encoder = optimizer.param_groups
        ids = [[id(p) for p in group["params"]] for group in (rest, encoder)]
        expected_encoder = {id(p) for p in model.net.encoder.parameters() if p.requires_grad}
        expected_all = {id(p) for p in model.parameters() if p.requires_grad}
        self.assertEqual(set(ids[1]), expected_encoder)
        self.assertFalse(set(ids[0]) & set(ids[1]))
        self.assertEqual(set(ids[0]) | set(ids[1]), expected_all)
        self.assertEqual(len(ids[0]) + len(ids[1]), len(expected_all))
        self.assertEqual(rest["lr"], 2e-4)
        self.assertEqual(encoder["lr"], 4e-5)
        self.assertEqual(rest["weight_decay"], encoder["weight_decay"])
        self.assertIn(id(model.forensic.weight), ids[0])
        self.assertIn(id(model.classifier.weight), ids[0])

    def test_warmup_cosine_preserves_encoder_ratio_and_scaled_optimizer_resume(self):
        model = Tiny()
        optimizer = train.build_optimizer(model, 2e-4, .01, .2)
        scheduler = cosine_scheduler_with_warmup(optimizer, 20, 3)
        self.assertEqual(scheduler.base_lrs, [2e-4, 4e-5])
        for _ in range(21):
            self.assertAlmostEqual(optimizer.param_groups[1]["lr"], optimizer.param_groups[0]["lr"] * .2, places=18)
            optimizer.step()
            scheduler.step()
        restored = train.build_optimizer(model, 2e-4, .01, .2)
        restored_scheduler = cosine_scheduler_with_warmup(restored, 20, 3)
        restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        restored_scheduler.load_state_dict(copy.deepcopy(scheduler.state_dict()))
        self.assertEqual(restored_scheduler.get_last_lr(), scheduler.get_last_lr())

    def test_invalid_scales_fail_before_model_or_data_access(self):
        for scale in (0., -.2, 1.01, float("nan"), float("inf"), -float("inf")):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "encoder_lr_scale"):
                train.build_optimizer(None, .001, .01, scale)
            argv = ["aic.train", "--data", "unused", "--index", "unused", "--encoder-lr-scale=" + str(scale)]
            with mock.patch("sys.argv", argv), mock.patch.object(train.pd, "read_csv") as read, \
                    mock.patch.object(train, "build_model") as build, self.assertRaisesRegex(ValueError, "encoder_lr_scale"):
                train.main()
            read.assert_not_called()
            build.assert_not_called()

    def test_resume_mismatch_aborts_before_optimizer_load_but_init_from_accepts_new_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(img_path=f"unused{i}.png", mask_path="", label=i % 2, group=str(i),
                split="train" if i < 2 else "val", stage="stage2", kind="src_neg" if i % 2 == 0 else "stage2_pos",
                recompress=0, source="ps", area_frac=.1 if i % 2 else 0.) for i in range(4)]
            manifest = root / "index.csv"
            pd.DataFrame(rows).to_csv(manifest, index=False)
            for saved_scale, requested, mode in ((None, .2, "resume"), (.2, 1., "resume"), (None, .2, "init-from")):
                model = Tiny()
                checkpoint = dict(model=model.state_dict(), args={}, epoch=1, optimizer={"unused": "invalid"})
                if saved_scale is not None:
                    checkpoint["args"]["encoder_lr_scale"] = saved_scale
                optimizer = train.build_optimizer(model, .001, .01, requested)
                argv = ["aic.train", "--data", "unused", "--index", str(manifest), "--prepared-index",
                    "--out", str(root / f"run-{saved_scale}-{mode}"), "--epochs", "0", "--num-workers", "0",
                    "--ema-decay", "0", "--encoder-weights", "none", "--" + mode, "synthetic",
                    "--encoder-lr-scale", str(requested)]
                with mock.patch("sys.argv", argv), mock.patch.object(train, "build_model", return_value=model), \
                        mock.patch.object(train, "build_optimizer", return_value=optimizer), \
                        mock.patch.object(optimizer, "load_state_dict") as load_optimizer, \
                        mock.patch.object(train, "make_source"), mock.patch.object(train, "ManipulationDataset"), \
                        mock.patch.object(train, "make_balanced_sampler", return_value=None), \
                        mock.patch.object(train, "DataLoader", return_value=[{}]), \
                        mock.patch.object(train.torch, "load", return_value=checkpoint), \
                        mock.patch("torch.cuda.is_available", return_value=False), mock.patch("builtins.print"):
                    if mode == "resume":
                        with self.assertRaisesRegex(ValueError, "different encoder_lr_scale"):
                            train.main()
                    else:
                        train.main()
                load_optimizer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
