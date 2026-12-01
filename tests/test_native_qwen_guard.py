"""Eligibility tests require the Tabby Torch environment, but allocate no VRAM."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref
import torch
from exllamav3.modules import native_qwen as n


class Owner:
    loaded_tp = False


class Input:
    ndim = 4
    shape = (1, 1, 4, 2560)
    dtype = torch.float32
    is_cuda = True
    device = torch.device('cuda:0')
    def is_contiguous(self):
        return True


class TestGuard(unittest.TestCase):
    def setUp(self):
        self.owner = Owner()
        self.owner.caps = {}
        self.owner.modules = [SimpleNamespace(device='cpu', caps={'prefer_cpu': True}),
                              SimpleNamespace(device='cuda:0', caps={})]
        a, h = n.GatedResidual.__new__(n.GatedResidual), n.GatedResidual.__new__(n.GatedResidual)
        for site in (a, h):
            site.use_combine = True
            site.device = torch.device('cuda:0')
        m = n.BlockSparseMLP.__new__(n.BlockSparseMLP)
        for key in ('router_pre_norm', 'routed_pre_norm', 'routed_post_norm', 'shared_experts_post_norm',
                    'latent_in', 'latent_out', 'per_expert_scale', 'cpu_split_first', 'routing_device', 'shared_experts'):
            setattr(m, key, None)
        for key in ('cpu_offload', 'tp_reduce', 'alt_residual_channel'):
            setattr(m, key, False)
        m.device = torch.device('cuda:0')
        m.bc, m.is_quantized, m.router_type, m.num_slices = object(), True, 'std', 1
        m.config = SimpleNamespace(infer_params=SimpleNamespace(no_reconstruct=False))
        m.intermediate_size, m.num_local_experts, m.num_experts = 512, 512, 512
        self.block = SimpleNamespace(_native_qwen_owner=weakref.ref(self.owner),
                                     attn_hc=a, mlp_hc=h, mlp=m, attn=SimpleNamespace(device=m.device))
        for key in ('attn_norm', 'mlp_norm', 'attn_post_norm', 'mlp_post_norm', 'layer_scalar_f',
                    'attn_resid_scalar', 'mlp_resid_scalar'):
            setattr(self.block, key, None)
        self.sentinel = object()
        m.routing_cfg = SimpleNamespace(gate_i8=object(), router_bias=None)
        for key in ('fn_h', 'upx_h', 'w_h', 'rms_eps'):
            setattr(a, key, None)
            setattr(h, key, None)
        for site in (a, h):
            site.proj_h = torch.empty((8, 16), dtype=torch.half)
            site.proj_m = 5
        for key in ('gate_tensor', 'gate_tensor_t', 'gate_sb', 'router_logits_bsz1',
                    'selected_experts_bsz1', 'routing_weights_bsz1'):
            setattr(m.routing_cfg, key, None)

    def get(self, params=None, x=None):
        with patch.object(n, 'ext', SimpleNamespace(BC_QwenBlock=lambda *args: self.sentinel,
                          native_qwen_unfolded_gr=1,
                          native_qwen_mtp_max_q_len=getattr(self, 'max_rows', 0),
                          native_qwen_max_batch=getattr(self, 'max_batch', 0))), \
             patch.object(n, '_gate_t'):
            return n.get_native_block(self.block, x or Input(), params or {})

    def test_single_gpu_with_cpu_embedding(self):
        self.assertIs(self.get(), self.sentinel)
        self.assertIs(self.get(), self.sentinel)

    def test_tp_and_multigpu_fallback(self):
        self.owner.loaded_tp = True
        self.assertIsNone(self.get())
        self.owner.loaded_tp = False
        self.owner.modules.append(SimpleNamespace(device='cuda:1', caps={}))
        self.assertIsNone(self.get())

    def test_unsupported_params(self):
        for params in ({'capture': None}, {'quant_preserve': False}, {'recurrent_history': True},
                       {'prefill': True}, {'backend': None}, {'export_state_layers': []}):
            self.assertIsNone(self.get(params))

    def test_shapes_and_offload(self):
        for shape in ((2, 1, 4, 2560), (1, 2, 4, 2560)):
            x = Input()
            x.shape = shape
            self.assertIsNone(self.get(x=x))
        self.block.mlp.cpu_offload = True
        self.assertIsNone(self.get())

    def test_old_extension(self):
        with patch.object(n, 'ext', SimpleNamespace()):
            self.assertIsNone(n.get_native_block(self.block, Input(), {}))

    def test_folded_projection_extension_fallback(self):
        with patch.object(n, 'ext', SimpleNamespace(BC_QwenBlock=object())):
            self.assertIsNone(n.get_native_block(self.block, Input(), {}))

    def test_upstream_folded_expert_scale_fallback(self):
        # 1.5.4 keeps the compensation in routing_cfg, not per_expert_scale.
        self.block.mlp.interm_div = 2.0
        self.assertIsNone(self.get())

    def test_unfolded_projection_bundle(self):
        with patch.object(n.native_plan, 'qwen', return_value=self.sentinel) as emit:
            self.assertIs(self.get(), self.sentinel)
        weights = emit.call_args.args[0]
        for offset, site in ((0, self.block.attn_hc), (3, self.block.mlp_hc)):
            self.assertEqual(weights[offset].shape[0], site.proj_m)
            self.assertEqual(weights[offset].data_ptr(), site.proj_h.data_ptr())

    def test_fp32_router_without_int8_operands(self):
        cfg = self.block.mlp.routing_cfg
        cfg.logits_dtype = torch.float
        cfg.gate_i8 = cfg.gate_sb = None
        real_empty = torch.empty
        def cpu_empty(*args, **kwargs):
            kwargs['device'] = 'cpu'
            return real_empty(*args, **kwargs)
        with patch.object(n.torch, 'empty', side_effect=cpu_empty), \
             patch.object(n.native_plan, 'qwen', return_value=self.sentinel) as emit:
            self.assertIs(self.get(), self.sentinel)
        weights = emit.call_args.args[0]
        self.assertEqual(weights[8].numel(), 0)
        self.assertEqual(weights[8].dtype, torch.int8)
        self.assertEqual(weights[9].numel(), 0)
        self.assertEqual(weights[9].dtype, torch.float)

    def test_half_router_still_requires_int8_operands(self):
        self.block.mlp.routing_cfg.gate_i8 = None
        self.assertIsNone(self.get())

    def test_native_boundary_consumes_stock_weighted_copy(self):
        from exllamav3.modules import transformer
        x = torch.zeros((1, 1, 4, 8))
        params = {'gr_weighted': (self.block.attn_hc, x.data_ptr(), x.clone())}
        def begin(value):
            self.assertNotIn('gr_weighted', params)
            return value
        native = SimpleNamespace(begin=begin, finish=lambda x, y: x.add_(1))
        block = SimpleNamespace(attn=SimpleNamespace(forward=lambda y, p: y), out_dtype=None)
        with patch.object(transformer, '_native_qwen_enabled', True), \
             patch.object(n, 'get_native_block', return_value=native):
            result = transformer.TransformerBlock.forward(block, x, params)
        self.assertTrue(torch.equal(result, torch.ones_like(x)))
        self.assertNotIn('gr_weighted', params)


class TestMTPGuard(TestGuard):
    def setUp(self):
        super().setUp()
        self.max_rows = 5
        self.owner.config = SimpleNamespace(arch_string='Qwen4ExpForConditionalGeneration')
        self.owner.modules += [SimpleNamespace(device='cuda:0', caps={}, key='trunk.final_mixer'),
                               SimpleNamespace(device='cuda:0', caps={})]
        self.owner.logit_layer_idx = 3
        self.draft = Owner()
        self.draft.caps = {'mtp_draft': True}
        self.draft.modules = [SimpleNamespace(device='cuda:0', caps={})]
        self.draft.config = SimpleNamespace(mtp_num_hidden_layers=1)
        self.draft.attached_model = weakref.ref(self.owner)
        self.owner._native_qwen_mtp_draft = weakref.ref(self.draft)
        self.cache = SimpleNamespace(max_history=4)
        self.state = SimpleNamespace(cache=self.cache, exported=False)
        self.params = dict(export_state_norm_keys={'trunk.final_mixer'}, recurrent_history=True,
                           recurrent_states=[self.state], cache=self.cache)
        self.verify = Input()
        self.verify.shape = (1, 5, 4, 2560)

    def test_verification_and_bootstrap(self):
        self.assertIs(self.get(self.params, self.verify), self.sentinel)
        self.assertIs(self.get(self.params, self.verify), self.sentinel)
        self.assertIs(self.get(self.params | {'recurrent_history': False}), self.sentinel)

    def test_history_and_export_contract(self):
        for changed in ({'recurrent_history': False}, {'recurrent_states': []},
                        {'cache': SimpleNamespace(max_history=4)},
                        {'export_state_norm_keys': {'another.module'}},
                        {'export_state_layers': [0]}, {'prefill': True}):
            self.assertIsNone(self.get(self.params | changed, self.verify))
        self.cache.max_history = 3
        self.assertIsNone(self.get(self.params, self.verify))
        self.cache.max_history = 4
        self.state.exported = True
        self.assertIsNone(self.get(self.params, self.verify))

    def test_other_windows_and_cross_gpu(self):
        for q in (2, 3, 4, 6, 8):
            x = Input()
            x.shape = (1, q, 4, 2560)
            self.assertIsNone(self.get(self.params, x))
        self.draft.modules[0].device = 'cuda:1'
        self.assertIsNone(self.get(self.params, self.verify))

    def test_attached_head(self):
        self.block._native_qwen_owner = weakref.ref(self.draft)
        params = {'target_hidden': SimpleNamespace(shape=(1, 1, 10240))}
        self.assertIs(self.get(params), self.sentinel)
        self.assertIsNone(self.get(params | {'recurrent_history': True}))
        self.assertIsNone(self.get(params | {'prefill': True}))
        self.assertIsNone(self.get({'target_hidden': SimpleNamespace(shape=(1, 1, 2560))}))
        self.owner.modules[1].device = 'cuda:1'
        self.assertIsNone(self.get(params))

    def test_old_native_extension_mtp_falls_back(self):
        self.max_rows = 0
        self.assertIsNone(self.get(self.params, self.verify))
        self.assertIs(self.get(), self.sentinel)  # Existing non-MTP native path survives.


class TestConcurrentGuard(TestMTPGuard):
    def setUp(self):
        super().setUp()
        self.max_batch = 4

    def batch(self, b, q=1):
        x = Input(); x.shape = (b,q,4,2560)
        params = dict(cache=self.cache, block_table=SimpleNamespace(ndim=2,shape=(b,16)),
                      cache_seqlens=SimpleNamespace(shape=(b,)),
                      recurrent_states=[SimpleNamespace(slot=i,cache=self.cache,exported=False) for i in range(b)])
        return x,params

    def test_batch_rows_and_dynamic_shapes(self):
        for b in (4,3,2,3,4):
            x,p=self.batch(b)
            self.assertIs(self.get(p,x),self.sentinel)

    def test_batch_ownership_contract(self):
        x,p=self.batch(2)
        p['recurrent_states'][1].slot=0
        self.assertIsNone(self.get(p,x))
        p['recurrent_states'][1].slot=1
        p['recurrent_states'][1].cache=object()
        self.assertIsNone(self.get(p,x))
        x,p=self.batch(2)
        p['block_table'].shape=(1,16)
        self.assertIsNone(self.get(p,x))
        for b in (0,5,8):
            x,p=self.batch(b)
            self.assertIsNone(self.get(p,x))

    def test_concurrent_mtp_boundary(self):
        for b in (2,3,4):
            x,p=self.batch(b,5)
            p.update(export_state_norm_keys={'trunk.final_mixer'}, recurrent_history=True)
            self.assertIsNone(self.get(p,x))
        self.block._native_qwen_owner=weakref.ref(self.draft)
        for b in (2,3):
            x,p=self.batch(b)
            p['target_hidden']=SimpleNamespace(shape=(b,1,10240))
            self.assertIs(self.get(p,x),self.sentinel)
        x,p=self.batch(4)
        p['target_hidden']=SimpleNamespace(shape=(4,1,10240))
        self.assertIsNone(self.get(p,x))

    def test_previous_extension_batch_fallback(self):
        self.max_batch=0
        x,p=self.batch(2)
        self.assertIsNone(self.get(p,x))
        self.assertIs(self.get(),self.sentinel)


if __name__ == '__main__':
    unittest.main()
