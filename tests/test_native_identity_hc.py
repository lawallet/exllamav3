"""Compiled identity-HC: precision, pointer patching and transactional guards."""
import pytest
import torch
import gc
import weakref
from exllamav3.modules import native_hy4
from exllamav3.modules.hyperconnections import HyperConnection
from exllamav3.modules.rmsnorm import RMSNorm

pytestmark=pytest.mark.skipif(not torch.cuda.is_available() or not native_hy4.available,
                            reason='Compiled identity-HC CUDA extension required')

def site(dtype,key):
    h=HyperConnection(None,key,4,3072,0,1e-6,1e-5,comb=False,post_scale=2.0,post_eps=1e-6)
    h.device=torch.device('cuda:0')
    h.fn=torch.randn(8,12288,device=h.device)*.01;h.fn_h=h.fn.half()
    h.base=torch.randn(8,device=h.device);h.scale=torch.tensor([.3,.7],device=h.device)
    norms=[]
    for suffix in ('input','post'):
        n=RMSNorm(None,key+suffix,1e-5);n.device=h.device
        n.weight=(1+.1*torch.randn(3072,device=h.device)).to(dtype);norms.append(n)
    return h,*norms

def mixed(s,x):
    h,n,_=s;p,_,y,done=h.mix_norm(x,{},n);assert not done
    return p.clone(),n.forward(y,{},out_dtype=torch.half)

def applied(s,x,y,p):
    h,_,n=s;h.apply_(x,n.forward(y,{},out_dtype=torch.float),p,None,{})

@pytest.mark.parametrize('batch',[1,2,3])
@pytest.mark.parametrize('query',[1,2,3,4,5,6])
@pytest.mark.parametrize('dtype',[torch.half,torch.bfloat16])
@pytest.mark.parametrize('graphs',[False,True])
@torch.inference_mode()
def test_exact_stages_changing_caller_storage(batch,query,dtype,graphs):
    torch.manual_seed(177)
    sites=[site(dtype,'a'),site(dtype,'m')]
    plan=native_hy4.IdentityHCPlan(sites,batch,query);plan.set_graphs(graphs)
    for scale in (1.,100000.,.01):
        x=torch.randn(batch,query,4,3072,device='cuda:0')*scale;ref=x.clone()
        p0,expected=mixed(sites[0],ref)
        assert torch.equal(plan.begin(x),expected);assert torch.equal(x,ref)
        y=torch.randn(batch,query,3072,device='cuda:0')
        applied(sites[0],ref,y,p0);p1,expected=mixed(sites[1],ref)
        assert torch.equal(plan.middle(x,y),expected);assert torch.equal(x,ref)
        y=torch.randn_like(y);applied(sites[1],ref,y,p1)
        plan.finish(x,y);assert torch.equal(x,ref)
    assert plan.graph_captures==(3 if graphs else 0)
    assert plan.graph_replays==(9 if graphs else 0)

@torch.inference_mode()
def test_rejection_before_mutation():
    sites=[site(torch.half,'a'),site(torch.half,'m')]
    plan=native_hy4.IdentityHCPlan(sites,1,1)
    x=torch.randn(1,1,4,3072,device='cuda:0');before=x.clone()
    y=torch.zeros(1,1,3072,device='cuda:0')
    with pytest.raises(RuntimeError,match='order'):plan.finish(x,y)
    plan.begin(x)
    with pytest.raises(RuntimeError,match='boundary'):plan.middle(x,y.half())
    with pytest.raises(RuntimeError,match='live residual'):plan.middle(x.clone(),y)
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(RuntimeError,match='stream'):plan.middle(x,y)
    assert torch.equal(x,before)
    plan.middle(x,y);plan.finish(x,y)
    before=x.clone()
    sites[1][2].weight.data=sites[1][2].weight.clone()
    with pytest.raises(RuntimeError,match='binding'):plan.begin(x)
    assert torch.equal(x,before)

@torch.inference_mode()
def test_invalid_constructor():
    sites=[site(torch.half,'a'),site(torch.half,'m')]
    sites[0][0].fn_h=torch.zeros(8,12288,device='cuda:0')
    with pytest.raises(RuntimeError,match='gate weights'):
        native_hy4.IdentityHCPlan(sites,1,1)

@torch.inference_mode()
def test_compiled_guard_mutation_stream_and_owner_lifetime():
    class Owner:pass
    o=Owner();o.weight=torch.ones(8,device='cuda:0');o.epsilon=1e-5;o.adapters={}
    x=torch.ones(1,1,4,3072,device='cuda:0')
    guard=native_hy4.native_plan.ext.NativeModuleGuard(
        [(o,'weight',True),(o,'epsilon',False),(o,'optional_mode',False),(o,'adapters',False)],
        [o.weight],x,['capture'],['prefill'],['norm'])
    assert guard.check(x,{}) and guard.check(x.clone(),{})
    o.adapters['new']=object();assert not guard.check(x,{})
    o.adapters.clear();assert guard.check(x,{})
    o.weight.add_(1);assert guard.check(x,{})
    assert not guard.check(x,{'capture':False})
    assert not guard.check(x,{'prefill':True})
    assert not guard.check(x,{'export_state_norm_keys':['norm']})
    assert guard.check(x,{'export_state_norm_keys':['other']})
    o.optional_mode=False;assert not guard.check(x,{})
    del o.optional_mode;assert guard.check(x,{})
    o.epsilon=2e-5;assert not guard.check(x,{})
    o.epsilon=1e-5;assert guard.check(x,{})
    with torch.cuda.stream(torch.cuda.Stream()):assert not guard.check(x,{})
    original=o.weight;o.weight=o.weight.clone();assert not guard.check(x,{})
    o.weight=original;assert guard.check(x,{})
    o.weight.data=o.weight.clone();assert not guard.check(x,{})
    ref=weakref.ref(o);del o;gc.collect()
    assert ref() is None and not guard.check(x,{})


def test_registration_and_cpu_fallback(monkeypatch):
    from types import SimpleNamespace
    h=HyperConnection(None,'a',4,3072,0,1e-6,1e-5,comb=False)
    b=SimpleNamespace(config=SimpleNamespace(arch_string='Other'),attn_hc=h,mlp_hc=h,_native_plan_get=None)
    native_hy4.native_plan.register_block(b)
    assert b._native_plan_get is None
    b.config.arch_string='HYV4FlashForConditionalGeneration'
    native_hy4.native_plan.register_block(b)
    assert b._native_plan_get is native_hy4.get_native_block
    monkeypatch.setattr(native_hy4.native_plan,'enabled',True)
    assert b._native_plan_get(b,torch.zeros(1,1,4,3072),{}) is None
    monkeypatch.setattr(native_hy4,'graphs_enabled',False)
    assert b._native_plan_get(b,None,{}) is None


def test_sequence_guard_detects_in_place_edits_and_pins_members():
    class Owner:pass
    owner=Owner();member=Owner();reference=weakref.ref(member)
    owner.members=[member];owner.empty=[]
    x=torch.ones((1,1,4,3072),device='cuda:0')
    guard=native_hy4.native_plan.ext.NativeModuleGuard(
        [(owner,'members',True),(owner,'empty',True)],[],x,[],[],[])
    assert guard.check(x,{})
    owner.members[0]=Owner();del member;gc.collect()
    assert reference() is not None and not guard.check(x,{})
    owner.members[0]=reference();assert guard.check(x,{})
    owner.empty.append(Owner());assert not guard.check(x,{})
    owner.empty.clear();assert guard.check(x,{})
    original=owner.members;owner.members=list(original);assert not guard.check(x,{})
    owner.members=original;assert guard.check(x,{})
    owner.members.clear();del original;assert reference() is not None
    del guard;gc.collect();assert reference() is None


@torch.inference_mode()
def test_guard_retains_original_allocation_after_tensor_data_rebind():
    class Owner:pass
    owner=Owner();owner.weight=torch.empty(4*1024*1024,device='cuda:0')
    x=torch.zeros((1,1,4,3072),device='cuda:0')
    guard=native_hy4.native_plan.ext.NativeModuleGuard([(owner,'weight',True)],[owner.weight],x,[],[],[])
    torch.cuda.synchronize();before=torch.cuda.memory_allocated(x.device)
    owner.weight.data=torch.empty_like(owner.weight)
    assert not guard.check(x,{})
    pinned=torch.cuda.memory_allocated(x.device)
    assert pinned-before>=owner.weight.nbytes,'Rebinding released the captured allocation'
    del guard;gc.collect()
    assert pinned-torch.cuda.memory_allocated(x.device)>=owner.weight.nbytes


@torch.inference_mode()
def test_identity_plan_retains_original_weight_allocation_after_rebind():
    sites=[site(torch.half,'a'),site(torch.half,'m')]
    plan=native_hy4.IdentityHCPlan(sites,1,1)
    weight=sites[0][0].fn_h
    torch.cuda.synchronize();before=torch.cuda.memory_allocated(weight.device)
    weight.data=torch.empty_like(weight)
    assert torch.cuda.memory_allocated(weight.device)-before>=weight.nbytes
    x=torch.zeros((1,1,4,3072),device=weight.device)
    with pytest.raises(RuntimeError,match='binding'):plan.begin(x)


@torch.inference_mode()
def test_block_region_owns_hc_scratch_across_shape_and_cache_eviction(monkeypatch):
    from exllamav3.modules.native_regions import build_block
    from exllamav3.modules.mlp import GatedMLP
    from exllamav3.util.tensor import g_tensor_cache
    class Owner:pass
    b=Owner();b.config=Owner();b.config.arch_string='HYV4FlashForConditionalGeneration'
    b.device=torch.device('cuda:0');b.attn=Owner();b.attn.device=b.device
    b.mlp=object.__new__(GatedMLP);b.mlp.bc=object();b.mlp.device=b.device
    b.attn_hc,b.attn_norm,b.attn_post_norm=site(torch.half,'a')
    b.mlp_hc,b.mlp_norm,b.mlp_post_norm=site(torch.half,'m')
    monkeypatch.setattr(GatedMLP,'forward',lambda self,x,params:x.float())
    sites=[(b.attn_hc,b.attn_norm,b.attn_post_norm),(b.mlp_hc,b.mlp_norm,b.mlp_post_norm)]
    regions=[];references=[]
    for query in (1,2,3):
        x=torch.randn(1,query,4,3072,device=b.device)
        plan=build_block(b,x)
        plan.retain(native_hy4._binding_guard(b,sites,x,True))
        references.extend(weakref.ref(t) for h,_,_ in sites for t in h.ws_cache[1])
        regions.append((plan,x))
    b.attn_hc.ws_cache=b.mlp_hc.ws_cache=None
    torch.cuda.synchronize();g_tensor_cache.drop_all();gc.collect()
    assert all(ref() is not None for ref in references)
    for plan,x in regions:
        expected=x.clone();attn=torch.randn((*x.shape[:2],3072),device=x.device,dtype=x.dtype)
        post,_=mixed(sites[0],expected);applied(sites[0],expected,attn,post)
        post,y=mixed(sites[1],expected);applied(sites[1],expected,y.float(),post)
        plan.begin(x);plan.complete(x,attn)
        assert torch.equal(x,expected)


def test_wide_mlp_guard_covers_sequence_lora_and_policy_changes(monkeypatch):
    import copy
    from exllamav3.modules import native_regions
    from exllamav3.modules.mlp import GatedMLP
    from exllamav3.modules.multilinear import MultiLinear
    from exllamav3.modules.linear import Linear
    from exllamav3.modules.quant import LinearEXL3
    class Owner:pass
    m=object.__new__(GatedMLP);m.bc=object();m.tp_reduce=False;m.num_slices=1;m.out_dtype=torch.float32
    m.config=Owner();m.config.infer_params=Owner();m.config.infer_params.no_reconstruct=False
    gu=object.__new__(MultiLinear);gu.ptrs_suh=torch.ones(2,device='cuda:0',dtype=torch.long)
    down=object.__new__(Linear);down.inner=object.__new__(LinearEXL3);down.lora_a_tensors={}
    m.multi_gu=[gu];m.downs=[down]
    monkeypatch.setattr(native_regions,'wide_enabled',True)
    assert native_regions.eligible_mlp(m,12)
    assert not native_regions.eligible_mlp(m,19)
    attributes=[];tensors=[];native_regions.mlp_bindings(m,attributes,tensors,12)
    x=torch.zeros((2,6,3072),device='cuda:0',dtype=torch.half)
    guard=native_hy4.native_plan.ext.NativeModuleGuard(attributes,tensors,x,[],[],[])
    assert guard.check(x,{})
    m.multi_gu[0]=copy.copy(gu);assert not guard.check(x,{})
    m.multi_gu[0]=gu;assert guard.check(x,{})
    m.downs[0]=copy.copy(down);assert not guard.check(x,{})
    m.downs[0]=down;assert guard.check(x,{})
    down.lora_a_tensors['adapter']=object()
    assert not guard.check(x,{}) and not native_regions.eligible_mlp(m,12)
    down.lora_a_tensors.clear();assert guard.check(x,{})
    m.config.infer_params.no_reconstruct=True
    assert not guard.check(x,{}) and not native_regions.eligible_mlp(m,12)
    m.config.infer_params.no_reconstruct=False;assert guard.check(x,{})
    gu.ptrs_suh.data=gu.ptrs_suh.clone();assert not guard.check(x,{})


@torch.inference_mode()
def test_factory_compiled_guard_requalification(monkeypatch):
    from exllamav3.modules.mla_attn import MLAttention
    from exllamav3.modules.mlp import GatedMLP
    class Owner:pass
    b=Owner();b.config=Owner();b.config.arch_string='HYV4FlashForConditionalGeneration'
    b.device=torch.device('cuda:0');b.attn=object.__new__(MLAttention);b.mlp=object.__new__(GatedMLP)
    for module in (b.attn,b.mlp):module.device=b.device;module.out_dtype=torch.float32
    b.attn_resid_scalar=b.mlp_resid_scalar=b.layer_scalar_f=None;b._native_hy4={}
    b.attn_hc,b.attn_norm,b.attn_post_norm=site(torch.half,'a')
    b.mlp_hc,b.mlp_norm,b.mlp_post_norm=site(torch.half,'m')
    monkeypatch.setattr(native_hy4.native_plan,'enabled',True)
    monkeypatch.setattr(native_hy4,'compiled_guards_enabled',True)
    monkeypatch.setattr(native_hy4,'regions_enabled',False)
    x=torch.randn(1,1,4,3072,device='cuda:0')
    plan=native_hy4.get_native_block(b,x,{})
    assert plan is not None and native_hy4.get_native_block(b,x.clone(),{}) is plan
    for params in ({'capture':False},{'backend':None},{'loras':[]},{'prefill':True},
                   {'export_state_norm_keys':[b.mlp_post_norm.key]}):
        before=x.clone()
        assert native_hy4.get_native_block(b,x,params) is None
        assert torch.equal(x,before)
        assert native_hy4.get_native_block(b,x,{}) is not None
    plan=native_hy4.get_native_block(b,x,{})
    b.mlp_post_norm.weight.data=b.mlp_post_norm.weight.clone()
    assert native_hy4.get_native_block(b,x,{}) is not plan
    b.attn.out_dtype=torch.half
    assert native_hy4.get_native_block(b,x,{}) is None
    b.attn.out_dtype=torch.float32
    b.mlp_hc.post_scale=3
    assert native_hy4.get_native_block(b,x,{}) is None
