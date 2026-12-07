"""Prepared fused operators own allocations, independently of tensor metadata."""
import gc

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.native_regions import capture
from testlib.exl3 import rand_linear
from testlib.moe import ptr_table


def prepared_moe(device):
    h = intermediate = 256
    experts, topk, slots = 4, 2, 16
    gen = torch.Generator().manual_seed(811)
    weights, operators, tables = {}, {}, {}
    for projection in ('g', 'u', 'd'):
        weights[projection] = [rand_linear(h, intermediate, 4, gen, device) for _ in range(experts)]
        operators[projection] = [ext.BC_LinearEXL3(
            w['trellis'], w['suh'], w['svh'], 4, None, False, True,
            torch.empty((1, h), device=device, dtype=torch.half)) for w in weights[projection]]
        tables[projection] = [ptr_table([w[name] for w in weights[projection]], device)
                              for name in ('trellis', 'suh', 'svh')]
    hidden = torch.empty((64, h), device=device, dtype=torch.half)
    gu = torch.empty((64, intermediate), device=device, dtype=torch.half)
    activation = torch.empty((32, intermediate), device=device, dtype=torch.half)
    output = torch.empty((32, h), device=device, dtype=torch.float)
    final = torch.empty((8, h), device=device, dtype=torch.float)
    args = dict(yh2=hidden, yh=hidden[:slots].view(slots, 1, h), interm_gu=gu,
        interm_g=gu[:slots].view(slots, 1, intermediate),
        interm_u=gu[slots:2*slots].view(slots, 1, intermediate),
        interm_a=activation[:slots].view(slots, 1, intermediate), interm_a2=activation,
        out_d=output[:slots].view(slots, 1, h), out_d2=output, out_d_sh=None,
        coop_ctr=torch.zeros(slots*(intermediate//128)+8*(h//128)+2*slots+3,
                             device=device, dtype=torch.int),
        had_u=torch.empty((slots, h), device=device, dtype=torch.half),
        dq_temp_up=torch.empty(0, device=device, dtype=torch.half),
        dq_temp_down=torch.empty(0, device=device, dtype=torch.half),
        min_expert=-1, max_expert=-1, act_silu=True, act_gelu=False, act_silu_oai=False,
        shared_experts=None, shared_gate=None, act_limit=0.,
        gates=operators['g'], ups=operators['u'], downs=operators['d'], out_bszn=final,
        gu_trellis_ptr=torch.cat((tables['g'][0], tables['u'][0])),
        gu_suh_ptr=torch.cat((tables['g'][1], tables['u'][1])),
        gu_svh_ptr=torch.cat((tables['g'][2], tables['u'][2])))
    for prefix, projection in (('gate', 'g'), ('up', 'u'), ('down', 'd')):
        args.update({prefix+'_ptrs_'+name: table
                     for name, table in zip(('trellis', 'suh', 'svh'), tables[projection])})
        args.update({prefix+'_K': 4., prefix+'_mcg': False, prefix+'_mul1': True})
    return ext.BC_BlockSparseMLP(**args), weights, tables, final, topk


@pytest.mark.parametrize('device_index', [0, 2])
@torch.inference_mode()
def test_prepared_storage_survives_metadata_relocation_and_graph_ownership(device_index):
    if not torch.cuda.is_available() or torch.cuda.device_count() <= device_index:
        pytest.skip('Requested CUDA architecture is unavailable')
    if getattr(ext, 'native_moe_prepared_storage_abi', 0) != 1:
        pytest.skip('Prepared MoE storage ABI required')
    device = torch.device('cuda', device_index)
    with torch.cuda.device(device):
        bc, weights, tables, output, topk = prepared_moe(device)
        assert bc.prepared_storage_count > 0
        cases = []
        for rows in (1, 2, 3, 8):
            x = torch.randn((rows, 256), device=device, dtype=torch.half) * .01
            selected = torch.arange(topk, device=device).repeat(rows, 1)
            routing = torch.full((rows, topk), .5, device=device, dtype=torch.half)
            bc.run_bszN(x, selected, routing)
            expected = output[:rows].cpu().clone()
            assert torch.isfinite(expected).all()
            cases.append((x, selected, routing, expected))
        x, selected, routing, expected = cases[2]
        def body():
            bc.run_bszN(x, selected, routing)
        graph, = capture([body], device)
        region = ext.NativeCapturedRegion(graph, [x], [output[:3]])
        region.retain(bc)
        # No old .data/Storage alias is kept by the test. Only the prepared
        # operator can keep its original allocations alive after these moves.
        weights['u'][0]['trellis'].data = torch.zeros_like(weights['u'][0]['trellis'])
        tables['u'][0].data = tables['u'][0].flip(0).clone()
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        for value, indices, scores, reference in cases:
            bc.run_bszN(value, indices, scores)
            assert torch.equal(output[:value.shape[0]].cpu(), reference)
        del bc, weights, tables, output, body, graph
        gc.collect()
        torch.cuda.empty_cache()
        result, = region.run([x])
        assert torch.equal(result.cpu(), expected)
