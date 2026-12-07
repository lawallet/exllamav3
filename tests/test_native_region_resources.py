"""Batched prefix transport and explicit lifetime contracts for native graphs."""
import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.native_regions import capture

pytestmark=pytest.mark.skipif(
    not torch.cuda.is_available() or getattr(ext,'native_resource_lease_abi',None)!=1,
    reason='Native region resource ABI required')


@pytest.mark.parametrize('leading',[(3,),(2,3)])
@torch.inference_mode()
def test_batched_prefix_copies_each_row_and_rejects_before_mutation(leading):
    table=torch.zeros((*leading,64),device='cuda',dtype=torch.int32)
    scalar=torch.ones((1,),device='cuda',dtype=torch.int32)
    result={}
    def body():result['out']=table.sum(-1)+scalar
    graph,=capture([body],table.device)
    region=ext.NativeCapturedRegion(graph,[table,scalar],[result['out']],[0])
    reference=table.clone()
    for width in (8,24,64,16):
        value=torch.randint(1,100,(*leading,width),device=table.device,dtype=table.dtype)
        reference[...,:width]=value
        actual,=region.run([value,scalar])
        assert torch.equal(table,reference)
        assert torch.equal(actual,reference.sum(-1)+scalar)
    before=table.clone();replays=region.replays
    invalid=[torch.zeros((*leading,0),device=table.device,dtype=table.dtype),
             torch.zeros((*leading,65),device=table.device,dtype=table.dtype),
             torch.zeros((*leading,16),device=table.device,dtype=torch.float32),
             torch.zeros((*leading,16),dtype=table.dtype),
             torch.zeros((*leading,32),device=table.device,dtype=table.dtype)[...,::2]]
    for value in invalid:
        with pytest.raises(RuntimeError,match='incompatible input'):
            region.run([value,scalar])
        assert torch.equal(table,before) and region.replays==replays
    # Same storage, compact rows: an overlapping pitched expansion is unsafe.
    rows=table.numel()//64
    alias=table.flatten()[:rows*16].view(*leading,16)
    with pytest.raises(RuntimeError,match='incompatible input'):
        region.run([alias,scalar])
    valid=torch.full((*leading,16),-5,device=table.device,dtype=table.dtype)
    with pytest.raises(RuntimeError,match='incompatible input'):
        region.run([valid,torch.zeros((2,),device=table.device,dtype=scalar.dtype)])
    assert torch.equal(table,before) and region.replays==replays
    # The exact fixed binding remains a valid no-copy invocation.
    region.run([table,scalar])


@torch.inference_mode()
def test_invalidation_drains_and_rejects_replay_and_guard():
    x=torch.zeros((1,64),device='cuda');result={}
    def body():
        torch.cuda._sleep(5_000_000)
        result['out']=x+1
    graph,=capture([body],x.device)
    region=ext.NativeCapturedRegion(graph,[x],[result['out']])
    lease=ext.NativeResourceLease();region.require_resource(lease)
    guard=ext.NativeModuleGuard([],[],x,[],[],[])
    guard.require_resource(lease)
    backend=object();guard.require_parameter('backend',backend)
    assert guard.check(x,{'backend':backend})
    assert not guard.check(x,{}) and not guard.check(x,{'backend':object()})
    with pytest.raises(RuntimeError,match='duplicate required parameter'):
        guard.require_parameter('backend',backend)
    out,=region.run([torch.ones_like(x)])
    done=torch.cuda.Event();done.record()
    lease.invalidate()
    assert done.query() and torch.equal(out,torch.full_like(out,2))
    assert not lease.alive and not guard.check(x,{'backend':backend})
    before=x.clone()
    with pytest.raises(RuntimeError,match='closed resource'):
        region.run([torch.zeros_like(x)])
    assert torch.equal(x,before)
    lease.invalidate()  # Closing twice is safe.
    with pytest.raises(RuntimeError,match='closed'):
        region.require_resource(lease)


@torch.inference_mode()
def test_private_block_abort_and_closed_resource_preserve_caller():
    residual=torch.zeros((1,1,4,64),device='cuda')
    boundary=torch.zeros((1,1,64),device='cuda');result={}
    def begin():result['out']=residual.mean(2).half()
    def tail():residual.add_(boundary.unsqueeze(2))
    graphs=capture([begin,tail],residual.device)
    block=ext.NativeCapturedBlock(*graphs,residual,boundary,result['out'])
    lease=ext.NativeResourceLease();block.require_resource(lease)
    x=torch.randn_like(residual);before=x.clone()
    block.begin(x);block.abort()
    assert torch.equal(x,before)
    block.begin(x);block.complete(x,torch.ones_like(boundary))
    assert torch.equal(x,before+1)
    before=x.clone();block.begin(x);lease.invalidate()
    with pytest.raises(RuntimeError,match='closed resource'):
        block.complete(x,torch.ones_like(boundary))
    assert torch.equal(x,before)
    block.abort()
    with pytest.raises(RuntimeError,match='closed resource'):
        block.begin(x)


@torch.inference_mode()
def test_cached_hy4_tp_block_survives_outer_capture(monkeypatch):
    from collections import Counter
    import threading
    from types import SimpleNamespace
    from exllamav3.modules import native_hy4_tp, native_hy4, native_plan

    monkeypatch.setattr(native_plan, 'enabled', True)
    monkeypatch.setattr(native_hy4, 'enabled', True)
    monkeypatch.setattr(native_hy4, 'graphs_enabled', True)
    stream = torch.cuda.Stream(device=0)
    with torch.cuda.stream(stream):
        residual = torch.zeros((1, 1, 4, 64), device='cuda:0')
        boundary = torch.zeros((1, 1, 64), device='cuda:0')
        state = {}
        def begin():
            state['out'] = residual.mean(2).half()
        def tail():
            residual.add_(boundary.unsqueeze(2))
        graphs = capture([begin, tail], residual.device)
        plan = ext.NativeCapturedBlock(*graphs, residual, boundary, state['out'])
        x = torch.randn_like(residual)
        guard = ext.NativeModuleGuard([], [], x, [], [], [])
        key = (x.device, tuple(x.shape), threading.get_ident())
        block = SimpleNamespace(
            _native_tp_plans={key: (guard, plan)},
            _native_tp_backend=SimpleNamespace(native_resource=None),
            _native_tp_stats={'fallbacks': Counter()},
        )
        plan.begin(x)
        plan.complete(x, torch.ones_like(boundary))
        # The cache must be the sole executor owner, so eviction actually tests
        # the destructor's stream drain while an outer capture is active.
        del plan, guard, graphs
        expected = x + 1
        outer = torch.cuda.CUDAGraph()
        with torch.cuda.graph(outer, stream=stream):
            assert native_hy4_tp.get_native_block(block, x, {}) is None
            output = x + 1
        outer.replay()
        stream.synchronize()
        assert torch.equal(output, expected)
        assert key in block._native_tp_plans
