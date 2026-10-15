import copy
import json
import unittest
from unittest import mock

import torch
from timm.models.maxxvit import checkpoint_filter_fn

from aic.model import init_experts_from_single, init_roi_from_576

FROZEN = '2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329'


def node(**children):
    module = torch.nn.Module()
    for name, child in children.items():
        module.add_module(name, child)
    return module


def tiny_model(size):
    encoder = node()
    spatial = size // 16 - 1
    for stage, (depth, heads) in enumerate(zip((2, 2, 5, 2), (2, 4, 8, 16))):
        blocks = torch.nn.ModuleList()
        for _ in range(depth):
            attention = {}
            for kind in ('block', 'grid'):
                bias = node()
                bias.window_size = (size // 32, size // 32)
                bias.register_parameter('relative_position_bias_table',
                                        torch.nn.Parameter(torch.randn(heads, spatial, spatial)))
                attention['attn_' + kind] = node(attn=node(rel_pos=bias))
            blocks.append(node(**attention))
        encoder.add_module('stages_' + str(stage), node(blocks=blocks))
    model = node(net=node(encoder=node(model=encoder), decoder=torch.nn.BatchNorm1d(2),
                          segmentation_head=torch.nn.Linear(2, 1), classification_head=torch.nn.Linear(2, 1)),
                 forensic=torch.nn.Conv2d(3, 2, 1))
    model.num_experts, model.encoder_normalization, model.forensic_fusion = 1, True, True
    return model


def fixture(size=448):
    common = dict(encoder='tu-maxvit_tiny_tf_512.in1k', decoder='unet', num_experts=1,
                  decoder_channels=[64,32,16,8,8], no_forensic_stem=False, encoder_normalization=True,
                  forensic_fusion=True, positive_only_dice=True, prepared_index=True, native_val=True)
    source = tiny_model(576).state_dict()
    ema = {key: value + .1 if value.is_floating_point() else value + 3 for key, value in source.items()}
    parent = dict(args={**common, 'size':576, 'epochs':16, 'encoder_weights':'imagenet'},
                  epoch=12, best=dict(aic=.9, threshold=.95, cls_threshold=0., min_area=0.),
                  model=source, ema=ema, manifest_sha256=FROZEN)
    history = [dict(epoch=i, aic=.9 if i == 12 else .01*i) for i in range(1,17)]
    args = {**common, 'size':size, 'epochs':6, 'encoder_weights':'none',
            'native_crop':size==384, 'roi_warm_start':True, 'init_from':'unused-parent.pth', 'init_from_ema':True}
    return tiny_model(size), parent, args, history


class RoiTransferTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def reject(self, model, parent, args, history, manifest=FROZEN):
        before = copy.deepcopy(model.state_dict())
        with mock.patch.object(model, 'load_state_dict', wraps=model.load_state_dict) as load:
            with self.assertRaises(ValueError):
                init_roi_from_576(model, parent, args, manifest, history)
            load.assert_not_called()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_both_fixed_geometries_match_timm_filter_ema_and_preserve_all_other_tensors(self):
        for size in (448,384):
            with self.subTest(size=size):
                model, parent, args, history = fixture(size)
                original = copy.deepcopy(parent)
                expected = checkpoint_filter_fn(parent['ema'], model)
                metadata = init_roi_from_576(model, parent, args, FROZEN, history)
                self.assertEqual(metadata, dict(recipe='maxvit576_ema_to_roi', parent_epoch=12, parent_epochs=16,
                    source_state='ema', source_size=576, target_size=size, resized_bias_tables=22, manifest_sha256=FROZEN))
                json.dumps(metadata)
                bias_keys = []
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
                    self.assertNotEqual(value.data_ptr(), parent['ema'][key].data_ptr())
                    if key.endswith('relative_position_bias_table'):
                        bias_keys.append(key)
                        self.assertEqual(value.shape[-2:], (size//16-1,size//16-1))
                    else:
                        torch.testing.assert_close(value, parent['ema'][key], rtol=0, atol=0)
                self.assertEqual(len(bias_keys), 22)
                for state in ('model','ema'):
                    for key, value in parent[state].items():
                        torch.testing.assert_close(value, original[state][key], rtol=0, atol=0)
                self.assertEqual(parent['args'], original['args'])

    def test_parent_recipe_architecture_and_target_bounds_are_strict_before_load(self):
        model, parent, args, history = fixture()
        common_bad = dict(encoder='other', decoder='fpn', num_experts=2, no_forensic_stem=True,
                          encoder_normalization=False, forensic_fusion=False, positive_only_dice=False,
                          prepared_index=False, native_val=False, v5_core_loss=True,
                          decoder_channels=None, limit_val=1, limit_train=1)
        for key, value in common_bad.items():
            with self.subTest(parent=key):
                self.reject(model, {**parent,'args':{**parent['args'],key:value}}, args, history)
            with self.subTest(target=key):
                self.reject(model, parent, {**args,key:value}, history)
        for key, value in dict(size=512, epochs=6, encoder_weights='none', native_crop=True,
                               roi_warm_start=True, roi_policy={}, init_from='ancestor', init_from_ema=True).items():
            with self.subTest(parent=key):
                self.reject(model, {**parent,'args':{**parent['args'],key:value}}, args, history)
        for key, value in dict(size=576, epochs=16, encoder_weights='imagenet', native_crop=True,
                               roi_warm_start=False).items():
            with self.subTest(target=key):
                self.reject(model, parent, {**args,key:value}, history)
        self.reject(model, parent, {**args, 'size':True}, history)
        self.reject(model, parent, {**args, 'num_experts':True}, history)
        self.reject(model, parent, {**args, 'decoder_channels':[64.,32,16,8,8]}, history)

    def test_manifest_completed_actual_best_ema_and_no_posthoc_or_roi_parent(self):
        model, parent, args, history = fixture()
        cases = [dict(parent, manifest_sha256='other'), dict(parent, ema=None),
                 dict(parent, epoch=13), dict(parent, epoch=True), dict(parent, posthoc={}),
                 dict(parent, roi_coarse=None), dict(parent, initialization={}),
                 dict(parent, best={**parent['best'], 'aic':.8}),
                 dict(parent, best={**parent['best'], 'threshold':float('nan')}),
                 dict(parent, best={**parent['best'], 'threshold_expert0':.95})]
        for case in cases:
            with self.subTest(keys=case.keys()): self.reject(model, case, args, history)
        for rows in (None, history[:-1], list(reversed(history)),
                     [dict(row,aic=float('inf')) if row['epoch']==16 else row for row in history],
                     [dict(row,aic=.9) if row['epoch']==2 else row for row in history]):
            self.reject(model, parent, args, rows)
        self.reject(model, parent, args, history, manifest='other')

    def test_invalid_tensor_keys_shapes_dtypes_meta_layout_or_values_never_partially_load(self):
        model, parent, args, history = fixture()
        key = 'net.classification_head.bias'
        for change in ('missing','extra','shape','dtype','meta','layout','nan','inf','bias-shape','bias-heads'):
            state = dict(parent['ema'])
            if change == 'missing': del state[key]
            elif change == 'extra': state['unexpected'] = torch.zeros(1)
            elif change == 'shape': state[key] = torch.zeros(2)
            elif change == 'dtype': state[key] = state[key].double()
            elif change == 'meta': state[key] = torch.empty_like(state[key], device='meta')
            elif change == 'layout': state[key] = state[key].to_sparse()
            elif change in ('nan','inf'): state[key] = torch.full_like(state[key], float(change))
            else:
                bias_key = next(k for k in state if k.endswith('relative_position_bias_table'))
                state[bias_key] = torch.zeros((2,33,33) if change=='bias-shape' else (3,35,35))
            with self.subTest(change=change): self.reject(model, {**parent,'ema':state}, args, history)
        target_key = next(k for k in parent['ema'] if k.endswith('relative_position_bias_table'))
        relpos = model.get_submodule(target_key.rsplit('.',1)[0])
        relpos.relative_position_bias_table = torch.nn.Parameter(torch.zeros(2,26,27))
        self.reject(model, parent, args, history)

    def test_unknown_bias_name_and_nonfinite_resize_result_rejected_without_mutation(self):
        model, parent, args, history = fixture()
        with mock.patch('timm.layers.pos_embed_rel.resize_rel_pos_bias_table',
                        side_effect=lambda value, window, shape: torch.full(shape,float('nan'))):
            self.reject(model, parent, args, history)
        key = next(k for k in parent['ema'] if k.endswith('relative_position_bias_table'))
        source = dict(parent['ema']); source['forensic.relative_position_bias_table'] = source.pop(key)
        relpos = model.get_submodule(key.rsplit('.',1)[0])
        value = relpos.relative_position_bias_table
        del relpos.relative_position_bias_table
        model.forensic.register_parameter('relative_position_bias_table', value)
        self.reject(model, {**parent,'ema':source}, args, history)

    def test_generic_warm_start_stays_exact_and_still_rejects_changed_resolution(self):
        model, parent, args, history = fixture()
        same = tiny_model(576)
        with mock.patch('timm.layers.pos_embed_rel.resize_rel_pos_bias_table', side_effect=AssertionError('legacy never resizes')):
            self.assertEqual(init_experts_from_single(same, parent, parent['args'], FROZEN), 'ema')
            for key, value in same.state_dict().items():
                torch.testing.assert_close(value, parent['ema'][key], rtol=0, atol=0)
            before = copy.deepcopy(model.state_dict())
            with self.assertRaisesRegex(ValueError, 'size'):
                init_experts_from_single(model, parent, args, FROZEN)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
