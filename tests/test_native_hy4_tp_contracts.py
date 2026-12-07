"""Transport ownership, full replica accounting, and mixed graph/eager ranks."""
import pytest
import torch
from exllamav3.model.model_tp_alloc import TPAllocation,TPAllocator


@pytest.mark.nogpu
def test_replicated_allocation_accounts_full_storage_and_restarts_slices():
    replica=TPAllocation('shared',channel_width=128,channel_unit='channels',
        channels_to_split=8,storage_per_device=11,storage_to_split=800,
        overhead_per_device=3,overhead_to_split=80,recons_temp=160,replicated=True,
        limit_key='mlp')
    split=TPAllocation('experts',channel_width=1,channel_unit='experts',
        channels_to_split=8,storage_to_split=800)
    alloc=TPAllocator([replica,split],num_tokens=4,output_num_tokens=4,dev_limits={'mlp':1})
    total,storage,overhead=alloc.initial_split([10000,20000,0])
    plan=alloc.compile_tp_plan()
    assert replica.current_split==[8,8,0]
    assert plan[0]['shared']==plan[1]['shared']==(0,1024,'channels')
    assert plan[2]['shared']==(0,0,'channels')
    assert storage[0]+storage[1]==2*811+800
    assert overhead[:2]==[4*83+160]*2 and total[2]==0
    assert sum(split.current_split)==8


@pytest.mark.nogpu
@pytest.mark.parametrize('constraint',['pin','affinity','cap'])
def test_replica_conflicting_placement_rejected(constraint):
    c=TPAllocation('shared',replicated=True,
        affinity_key='group' if constraint=='affinity' else None,
        max_devices=1 if constraint=='cap' else None)
    alloc=TPAllocator([c],1,1,pinned={'shared':0} if constraint=='pin' else None)
    with pytest.raises(ValueError,match='placement constraint'):
        alloc.initial_split([10000,10000])


@pytest.mark.nogpu
def test_engram_norms_branch_scales_and_history_semantics_roundtrip():
    from exllamav3.modules.ple import PLELayer
    from testlib.tp import DEVICE,FakeChild,FakeProducer,FakeConsumer,ctx,stub_loading
    keys=('ple_embedding','key_proj','value_proj','norm_key','norm_query','head_norm','value_norm')
    m=PLELayer(None,'engram',-1,64,4,128,3,2,2,0,1e-6,
        submodules={k:FakeChild(k) for k in keys},head_norm_keys=['h0','h1'],
        value_norm_key='value_norm.weight',branch_scale_keys=['b0','b1','b2','b3'],
        stateless=True,ngram_segment=False,ngram_fp8_rows=True,off_token_id=7)
    m.device=DEVICE;m.branch_scales=torch.randn(4,64,device=DEVICE)
    m.token_map=torch.arange(64,device=DEVICE)
    exported=m.tp_export({},FakeProducer())
    with stub_loading():
        owner=PLELayer.tp_import(ctx(consumer=FakeConsumer()),exported,{m.key:(0,1,'layer')})
        stub=PLELayer.tp_import(ctx(consumer=FakeConsumer()),exported,{m.key:(1,1,'layer')})
    for key in ('stateless','ngram_segment','ngram_fp8_rows','off_token_id',
                'head_norm_keys','value_norm_key','branch_scale_keys'):
        assert getattr(owner,key)==getattr(m,key)
    assert owner.head_norm.key=='head_norm' and owner.value_norm.key=='value_norm'
    assert torch.equal(owner.branch_scales,m.branch_scales)
    assert torch.equal(owner.token_map,m.token_map)
    assert not owner.recurrent_layers and not owner.caps.get('recurrent_cache')
    assert stub.stub and stub.branch_scales is None and not stub.caps.get('prefetch_ids')


def mixed_collective_program(ctx):
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.native_regions import capture
    backend=ctx.backend;backend.native_fp32_reduce=True
    backend.native_resource=ext.NativeResourceLease()
    fixed=torch.zeros(3072,device=ctx.device,dtype=torch.float32)
    region=None
    # Only one rank captures. A real warmup reduction here would deadlock.
    if ctx.rank==0:
        def body():backend.all_reduce(fixed)
        graph,=capture([body],fixed.device,warmup_functions=[lambda:fixed.zero_()])
        region=ext.NativeCapturedRegion(graph,[fixed],[fixed])
        region.require_resource(backend.native_resource)
    ctx.sync()
    outputs=[]
    for i in range(8):
        value=torch.full_like(fixed,(ctx.rank+1)*(i+.125))
        if region is None:backend.all_reduce(value);actual=value
        else:actual,=region.run([value])
        outputs.append(actual.cpu())
    ctx.sync()
    backend.native_resource.invalidate()
    if region is not None:
        with pytest.raises(RuntimeError,match='closed resource'):region.run([value])
    return outputs


@pytest.mark.multi_gpu(2)
def test_collective_capture_can_mix_with_eager_peer():
    from exllamav3.ext import exllamav3_ext as ext
    if getattr(ext,'native_resource_lease_abi',0)!=1:pytest.skip('New native resource ABI required')
    from testlib.tp_native import run_ranks
    results=run_ranks(mixed_collective_program,[0,1])
    for i,(a,b) in enumerate(zip(*results)):
        assert torch.equal(a,b) and torch.equal(a,torch.full_like(a,3*(i+.125)))
