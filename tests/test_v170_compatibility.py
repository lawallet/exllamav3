"""Release contracts that cross upstream configuration and native IR boundaries."""
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from exllamav3 import Config, Model
from exllamav3.generator.disk_cache import DiskPageCache
from exllamav3.modules import TransformerBlock, native_plan, native_tp
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.mlp import GatedMLP
from exllamav3.model.model_ls import Model_LSMixin

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize('limit', [8,32])
def test_backend_decode_capacity_respects_shared_row_storage(limit):
    from exllamav3.modules.attention_fn import bc_attn
    with patch.object(bc_attn, 'DECODE_MAX_BSZ', limit):
        assert bc_attn.decode_slot_ok(limit, 1)
        assert not bc_attn.decode_slot_ok(limit+1, 1)
        assert bc_attn.decode_slot_ok(8, 16)
        assert not bc_attn.decode_slot_ok(8, 17)
        assert not bc_attn.decode_slot_ok(16, 9)
        assert bc_attn.decode_slot_ok(32, 4) is (limit==32)


def test_nemotron_assignment_shapes_remain_above_fused_decode_capacity():
    from exllamav3.modules import block_sparse_mlp
    layer = BlockSparseMLP.__new__(BlockSparseMLP)
    layer.num_experts_per_tok = 22
    with patch.object(block_sparse_mlp, 'DECODE_MAX_BSZ', 32):
        assert layer._bszn_cap() == 11
        assert layer._bszn_max() < 12


@pytest.mark.parametrize('arch,moe,nested', [
    ('Qwen4MoeForConditionalGeneration', True, True),
    ('Qwen4MoeForCausalLM', True, False),
    ('Qwen4ForConditionalGeneration', False, True),
    ('Qwen4ForCausalLM', False, False),
])
def test_qwen4_config_and_native_registration(tmp_path, arch, moe, nested):
    text = dict(hidden_size=256, intermediate_size=512, moe_intermediate_size=512,
                num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                num_hidden_layers=2, vocab_size=1024, rms_norm_eps=1e-6,
                num_experts=8, num_experts_per_tok=2, hc_count=4,
                linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=32, linear_value_head_dim=32,
                layer_types=['linear_attention', 'indexed_attention'],
                mtp_num_hidden_layers=1, eos_token_id=[3, 4])
    payload = dict(architectures=[arch], **({'text_config': text} if nested else text))
    (tmp_path/'config.json').write_text(json.dumps(payload))
    cfg = Config.from_directory(str(tmp_path))
    assert cfg.use_moe is moe
    assert cfg.layer_types == ['linear_attention', 'full_attention']
    assert cfg.indexer_n_heads == (4 if moe else 16)
    assert cfg.indexer_head_dim == 256 and cfg.indexer_budget == 2048
    assert cfg.ple_layer_ids == []
    assert cfg.image_token_id == (248056 if nested else None)
    model = Model.from_config(cfg)
    blocks = [m for m in model.modules if type(m) is TransformerBlock]
    assert len(blocks) == 2
    assert all(type(b.mlp) is (BlockSparseMLP if moe else GatedMLP) for b in blocks)
    # TP GR plans leave both attention and dense/MoE sublayers in upstream code.
    assert all(native_tp.export_kind(b) == 'qwen' for b in blocks)
    assert all(b._native_qwen_owner() is model for b in blocks)


def test_disk_recurrent_instances_have_distinct_names():
    disk = DiskPageCache.__new__(DiskPageCache)
    layer = NS(module=NS(key='model.layers.0.attn'))
    layers = {(0, 0): layer, (0, 1): layer, (0, 2): layer}
    disk.recurrent_sides = {'target': (None, NS(get_all_recurrent_layers=lambda: layers))}
    assert disk._side_keymap('target') == {
        (0, 0): 'model.layers.0.attn',
        (0, 1): 'model.layers.0.attn#1',
        (0, 2): 'model.layers.0.attn#2',
    }


@pytest.mark.parametrize('arch,eligible', [
    ('Qwen4ExpForConditionalGeneration', True),
    ('Qwen4MoeForConditionalGeneration', True),
    ('Qwen4MoeForCausalLM', True),
    ('Qwen4ForConditionalGeneration', False),
    ('Qwen4ForCausalLM', False),
    ('UnrelatedForCausalLM', False),
])
def test_qwen4_mtp_guard_keeps_attachment_and_shape_contract(arch, eligible):
    from test_native_qwen_guard import TestMTPGuard
    fixture = TestMTPGuard()
    fixture.setUp()
    fixture.owner.config.arch_string = arch
    result = fixture.get(fixture.params, fixture.verify)
    assert (result is fixture.sentinel) is eligible
    # An alias must not bypass the existing rollback-history guard.
    fixture.cache.max_history = 3
    assert fixture.get(fixture.params, fixture.verify) is None


@pytest.mark.parametrize('with_draft', [False, True])
def test_generated_page_completes_another_jobs_pending_prefill(with_draft):
    from exllamav3.constants import PAGE_SIZE
    from exllamav3.generator.job import Job
    events = []
    ids = torch.arange(PAGE_SIZE)
    completed = NS(phash=b'old', access_serial=17, page_index=3,
                   sub_ref=lambda: events.append('release'))
    pending = NS(kv_position=9, page_index=6, sequence=torch.zeros_like(ids),
                 can_revert=True, prev_hash=b'wrong',
                 add_ref=lambda serial: events.append(('reference',serial)))
    seq = NS(allocated_pages=[completed], sequence_ids=NS(torch_slice=lambda a,b: ids),
             salt_hash=None,
             build_block_index_tensor=lambda: events.append('indices'))
    def cache(name):
        result = NS()
        def copy(other, src, dst, count):
            assert other is result
            events.append((name,src,dst,count))
        result.copy_page = copy
        return result
    job = NS(pagetable=NS(referenced_pages={b'new':pending}),
             generator=NS(recurrent_cache=None, cache=cache('target'),
                          draft_cache=cache('draft') if with_draft else None),
             pipeline_flush=lambda: events.append('flush'))
    with patch('exllamav3.generator.job.tensor_hash_checksum', return_value=b'new'):
        Job.hash_completed_page(job, seq, 0)
    assert seq.allocated_pages == [pending]
    assert pending.kv_position == PAGE_SIZE and not pending.can_revert
    assert pending.prev_hash is None and torch.equal(pending.sequence,ids)
    expected = ['flush', ('target',3,6,PAGE_SIZE)]
    if with_draft:
        expected.append(('draft',3,6,PAGE_SIZE))
    assert events == expected+['release','indices',('reference',17)]


@pytest.mark.parametrize('prefill', [False, True])
def test_residual_defer_stops_at_section_boundary(prefill):
    def block():
        b = TransformerBlock(None, 'block', layer_idx=0)
        b.device = torch.device('cpu')
        b.prepare_for_device = lambda x, p: x
        b.attn = NS(device=b.device, forward=lambda x, p: torch.ones_like(x))
        b.mlp = NS(forward=lambda x, p: torch.full_like(x, 2))
        return b
    first, second, excluded = block(), block(), block()
    owner = NS(fwd_modules=[(first, 0, 0), (second, 0, 1), (excluded, 0, 2)],
               last_kv_module_idx_instance=(2, 0), logit_layer_idx=99)
    params = {}
    from exllamav3.modules import transformer
    with patch.object(native_plan, 'enabled', False), \
         patch.object(transformer, '_native_qwen_enabled', False), \
         patch.object(transformer, '_native_glm_enabled', False):
        result = Model_LSMixin.run_section(owner, torch.zeros(1, 2, 8), params, 0, 2, prefill)
    assert torch.equal(result, torch.full_like(result, 6))
    assert 'resid_pending' not in params
    assert not params.get('resid_defer')
