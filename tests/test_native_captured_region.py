"""Ownership, binding validation and transactional boundaries of native regions."""
import gc
import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.native_regions import capture


@pytest.mark.parametrize('rows', [1, 3, 6, 8])
def test_owned_graph_survives_builder_and_changes_inputs(rows):
    x = torch.zeros((rows, 64), device='cuda', dtype=torch.float32)
    result = {}
    def body(): result['y'] = x.square().add(1)
    graph, = capture([body], x.device)
    region = ext.NativeCapturedRegion(graph, [x], [result['y']])
    del graph, result, body
    gc.collect()
    for scale in (1, 3, .25):
        value = torch.randn_like(x) * scale
        actual, = region.run([value])
        assert torch.equal(actual, value.square().add(1))
    assert region.replays == 3
    before = actual.clone()
    with pytest.raises(RuntimeError, match='incompatible input'):
        region.run([value.half()])
    assert torch.equal(actual, before)
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(RuntimeError, match='thread/stream'):
            region.run([value])
    x.data = x.clone()
    with pytest.raises(RuntimeError, match='changed fixed binding'):
        region.run([value])


def test_block_transaction_and_private_residual():
    residual = torch.zeros((1, 1, 4, 64), device='cuda')
    boundary = torch.zeros((1, 1, 64), device='cuda')
    state = {}
    def begin(): state['n'] = residual.mean(2).half()
    def tail(): residual.add_(boundary.unsqueeze(2))
    graphs = capture([begin, tail], residual.device)
    block = ext.NativeCapturedBlock(*graphs, residual, boundary, state['n'])
    del graphs, state
    for _ in range(3):
        x = torch.randn_like(residual)
        before = x.clone()
        y = block.begin(x)
        assert torch.equal(y, before.mean(2).half())
        assert torch.equal(x, before)
        with pytest.raises(RuntimeError, match='incomplete'):
            block.begin(x)
        with pytest.raises(RuntimeError, match='live residual'):
            block.complete(x.clone(), boundary)
        with pytest.raises(RuntimeError, match='incompatible input'):
            block.complete(x, boundary.half())
        assert torch.equal(x, before)
        update = torch.randn_like(boundary)
        block.complete(x, update)
        assert torch.equal(x, before + update.unsqueeze(2))
    assert block.graph_replays == 6


def test_prefix_input_growth_and_capacity():
    table=torch.zeros((1,64),device='cuda',dtype=torch.int32)
    count=torch.ones((),device='cuda',dtype=torch.int64)
    state={}
    def body():state['out']=table.index_select(1,count.view(1))
    graph,=capture([body],table.device)
    region=ext.NativeCapturedRegion(graph,[table,count],[state['out']],[0])
    for length in (8,24,64,16):
        value=torch.arange(length,device='cuda',dtype=torch.int32).view(1,length)
        index=torch.tensor(length-1,device='cuda')
        actual,=region.run([value,index])
        assert actual.item()==length-1
    with pytest.raises(RuntimeError,match='incompatible input'):
        region.run([torch.ones((1,65),device='cuda',dtype=torch.int32),count])
    # A padded page-table allocation may safely supply a bounded contiguous
    # view; sentinel padding must not reach the captured input or consumer.
    padded=torch.full((1,80),-1,device='cuda',dtype=torch.int32)
    padded[:,:64]=torch.arange(64,device='cuda',dtype=torch.int32)
    actual,=region.run([padded[:,:64],torch.tensor(63,device='cuda')])
    assert actual.item()==63


def test_cache_free_releases_native_region_references():
    import weakref
    from exllamav3.modules.native_hy4_state import _watch_layer
    class Owner:pass
    class Layer:
        def __init__(self):self.freed=False
        def free(self):self.freed=True
    owner=Owner();layer=Layer();key=('update',id(layer),1)
    owner._native_regions={key:object()}
    _watch_layer(layer,weakref.ref(owner))
    layer.free()
    assert layer.freed and not owner._native_regions
    layer=Layer();owner._native_regions={('update',id(layer),1):object()}
    _watch_layer(layer,weakref.ref(owner));reference=weakref.ref(layer)
    del layer;gc.collect()
    assert reference() is None and not owner._native_regions


def test_region_pins_external_weights_until_completion():
    import weakref
    x=torch.zeros((1,64),device='cuda');weight=torch.full_like(x,3);state={}
    def body():state['out']=x*weight
    graph,=capture([body],x.device)
    region=ext.NativeCapturedRegion(graph,[x],[state['out']])
    region.retain({'weight':weight})
    region.retain({'later_binding':object()})
    ref=weakref.ref(weight)
    del weight,body,graph,state;gc.collect()
    assert ref() is not None
    value=torch.randn_like(x);actual,=region.run([value])
    assert torch.equal(actual,value*3)
    del region;gc.collect()
    assert ref() is None


@torch.inference_mode()
def test_region_retains_original_input_allocation_after_rebind():
    x=torch.empty((1,4*1024*1024),device='cuda:0');state={}
    def body():state['out']=x+1
    graph,=capture([body],x.device)
    region=ext.NativeCapturedRegion(graph,[x],[state['out']])
    torch.cuda.synchronize();before=torch.cuda.memory_allocated(x.device)
    x.data=torch.empty_like(x)
    assert torch.cuda.memory_allocated(x.device)-before>=x.nbytes
    with pytest.raises(RuntimeError,match='changed fixed binding'):region.run([x])
