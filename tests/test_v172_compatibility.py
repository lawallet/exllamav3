"""Integration boundaries changed by upstream v1.7.1/v1.7.2."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from exllamav3.modules import transformer, native_plan
from exllamav3.modules.transformer import TransformerBlock
from exllamav3.modules.hyperconnections import GatedResidual
from exllamav3.model.model_tp_backend import TPBackendNative


@pytest.mark.nogpu
def test_previous_ids_arena_roundtrip_is_once_and_cpu_across_chunks():
    from exllamav3.model.model_tp import Model_TPMixin
    from exllamav3.model.model_tp_fn import mp_model_forward
    sends, receives = [], []
    def send(value):
        assert isinstance(value, torch.Tensor)
        sends.append(value)
        return ('arena', value)
    def receive(handle, cuda=None):
        assert isinstance(handle, tuple) and handle[0] == 'arena'
        receives.append((handle[1], cuda))
        return handle[1]
    model = Model_TPMixin()
    model.tp_producer = NS(clear=lambda: None, send=send)
    context = dict(backend=NS(end_cpu_reduce_jobs=lambda: None), modules=[],
                   inf_consumer=NS(recv=receive), device=0)
    for history in (torch.tensor([[-1, 2]]), torch.tensor([[3, 4]])):
        params = dict(prev_ids=history)
        x = torch.ones(1, 1, 8)
        shared, _ = model.prepare_inputs_for_tp(x, params)
        result = mp_model_forward(context, shared, params, -1, False, None)
        assert result is x and params['prev_ids'] is history
        assert sends[-2] is history and sends[-1] is x
        assert receives[-2][0] is history and receives[-2][1] is False
    assert len(sends) == len(receives) == 4


@pytest.mark.nogpu
def test_native_input_reduces_pending_partial_before_residual_add_once():
    x = torch.ones(1, 1, 8)
    partial = torch.full_like(x, 2)
    calls = []
    def reduce(value, contribution):
        assert value is partial and contribution is False
        calls.append(contribution)
        value.fill_(7)
    params = dict(resid_pending=partial, resid_pending_ar=False, backend=NS(all_reduce=reduce))
    transformer._flush_native_input(x, params)
    transformer._flush_native_input(x, params)
    assert torch.equal(x, torch.full_like(x, 8))
    assert calls == [False]
    assert 'resid_pending' not in params and 'resid_pending_ar' not in params


@pytest.mark.nogpu
def test_hy4_fp32_contract_cannot_enter_direct_or_deferred_wire_path():
    backend = TPBackendNative.__new__(TPBackendNative)
    backend.native_fp32_reduce = True
    backend.direct_max_wire = 65536
    value = torch.zeros(3072, dtype=torch.float32)
    assert not backend.can_direct_all_reduce(value)
    backend.arm_defer_all_reduce(True)
    assert not backend.try_defer_all_reduce(value, True)
    assert backend.take_deferred_all_reduce() is None
    backend.native_fp32_reduce = False
    assert backend.can_direct_all_reduce(value)


@pytest.mark.nogpu
def test_native_gated_residual_export_uses_successor_mix_and_retains_list():
    first = TransformerBlock(None, 'first', layer_idx=0)
    second = TransformerBlock(None, 'second', layer_idx=1)
    for block in (first, second):
        block.attn_hc = GatedResidual.__new__(GatedResidual)
        block.mlp_hc = GatedResidual.__new__(GatedResidual)
        block.attn = NS(device=block.device, forward=lambda y,p: y)
        block.mlp = NS(forward=lambda y,p: y)
        block._native_plan_get = lambda *args: NS(
            begin=lambda x: torch.full((1,1,8), 19., dtype=torch.half),
            middle=lambda x,y: y, finish=lambda x,y: None)
    first.mlp_hc.next_site = second.attn_hc
    second.mlp_hc.next_site = None
    exported = []
    params = dict(export_state_layers={0}, export_states=exported)
    x = torch.full((1,1,4,8), 3.)
    with patch.object(native_plan, 'enabled', True), \
         patch.object(transformer, '_native_qwen_enabled', False), \
         patch.object(transformer, '_native_glm_enabled', False):
        first.forward(x, params)
        assert exported == [] and params['_gr_export_next'] is second.attn_hc
        second.forward(x, params)
    assert params['export_states'] is exported and len(exported) == 1
    assert torch.equal(exported[0], torch.full((1,1,8), 19., dtype=torch.half))
    assert '_gr_export_next' not in params
