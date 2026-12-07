"""HY4 ordinary TP contracts and bounded rank-local native execution.

History and exported model semantics are independent of the optimization opt-in.
Attention/Engram stay on their whole-layer owners. Latent experts reduce in FP32
before rounding, and replicated projections publish one authoritative result.
DFly is deliberately outside this registration.
"""
import copy
import math
import threading
import torch
from . import native_plan, native_hy4

ARCH = 'HYV4FlashForConditionalGeneration'
ABSENT = ('capture', 'quant_preserve', 'loras', 'ovr', 'reconstruct',
          'activate_all_experts', 'capture_sens', 'capture_qmaps', 'capture_only',
          'moe_affinity', 'q_mlp_slice')
FALSE = ('prefill', 'tp_warmup', 'autosplit_measure', 'layer_instance')


def configure_context(context, architecture):
    if architecture != ARCH or context.get('native_hy4_tp'):
        return
    from ..model.model_tp_backend import TPBackendNative
    backend = context['backend']
    if type(backend) is not TPBackendNative:
        raise ValueError('HY4 ordinary TP currently requires the native backend')
    backend.native_fp32_reduce = True
    if getattr(native_plan.ext, 'native_resource_lease_abi', 0) == 1:
        backend.native_resource = native_plan.ext.NativeResourceLease()
    context['native_hy4_tp'] = True
    context['native_host_metadata'] = ('input_ids', 'cache_seqlens')


def latent_module(module):
    return (getattr(module.config, 'arch_string', None) == ARCH
            and module.latent_in is not None and module.latent_out is not None)


def configure_latent(module, context):
    if not context.get('native_hy4_tp') or module.latent_in is None:
        return
    if (module.latent_out is None or module.shared_experts is None
        or module.shared_experts.tp_reduce or module.routed_post_norm is not None
        or module.shared_experts_post_norm is not None):
        raise ValueError('Unsupported HY4 latent TP reduction boundary')
    module._native_hy4_tp_latent = True


def reduce_latent(module, value, params):
    if value.dtype != torch.float32:
        raise ValueError('HY4 routed TP sum must remain FP32 before projection')
    params['backend'].all_reduce(value, module.intermediate_size > 0 and module.num_local_experts > 0)


def register_aux(top, context):
    if not context.get('native_hy4_tp'):
        return
    from . import native_hy4_aux, native_hy4_state, native_hy4_selection
    for module in top:
        if getattr(module, 'stub', False) or getattr(module, 'num_q_heads', 1) == 0:
            continue
        module._native_hy4_tp_backend = context['backend']
        native_hy4_aux.register(module)
        native_hy4_state.register(module)
        native_hy4_selection.register(module)


def bind(block, context):
    block._native_plan_get = get_native_block


def _qualify(block, x, params):
    from .hyperconnections import HyperConnection
    from .rmsnorm import RMSNorm
    from .mla_attn import MLAttention
    if (x.ndim != 4 or not 1 <= x.shape[0] <= 3 or x.shape[1:] != (1,4,3072)
        or x.dtype != torch.float32 or x.device != block._native_tp_device or not x.is_contiguous()
        or params.get('backend') is not block._native_tp_backend
        or not getattr(block._native_tp_backend,'native_fp32_reduce',False)
        or any(k in params for k in ABSENT) or any(params.get(k) for k in FALSE)
        or type(block.attn) is not MLAttention or not block.attn.tp_reduce
        or block.attn.out_dtype != torch.float32 or not block.mlp.tp_reduce
        or any(getattr(block,k) is not None for k in ('attn_resid_scalar','mlp_resid_scalar','layer_scalar_f'))):
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():return None
    sites = ((block.attn_hc,block.attn_norm,block.attn_post_norm),
             (block.mlp_hc,block.mlp_norm,block.mlp_post_norm))
    for h,n,p in sites:
        if (type(h) is not HyperConnection or type(n) is not RMSNorm or type(p) is not RMSNorm
            or h.comb or h.carry_pre or (h.hc_mult,h.hidden_size,h.post_scale,h.sinkhorn_iters)!=(4,3072,2.,0)
            or any(not math.isfinite(v) or v<=0 for v in (h.rms_eps,h.hc_eps,h.post_eps))):return None
        for norm in (n,p):
            if (norm.groups!=1 or norm.span_heads or norm.unweighted or norm.skip_mm_embeddings
                or norm.constant_bias!=0 or norm.constant_scale!=1
                or not math.isfinite(norm.rms_norm_eps) or norm.rms_norm_eps<=0
                or norm.key in params.get('export_state_norm_keys',())):return None
        for t,shape,dtypes in ((h.fn,(8,12288),(torch.float32,)),(h.base,(8,),(torch.float32,)),
            (h.scale,(2,),(torch.float32,)),(n.weight,(3072,),(torch.half,torch.bfloat16)),
            (p.weight,(3072,),(torch.half,torch.bfloat16))):
            if t is None or t.shape!=shape or t.dtype not in dtypes or t.device!=x.device or not t.is_contiguous():return None
        if h.fn_h is None:h.fn_h=h.fn.half()
        if h.fn_h.shape!=h.fn.shape or h.fn_h.dtype!=torch.half or h.fn_h.device!=x.device or not h.fn_h.is_contiguous():return None
    return sites


def _region_eligible(m):
    from .mlp import GatedMLP
    from .block_sparse_mlp import BlockSparseMLP
    from .block_sparse_mlp_routing import routing_dots
    if m.bc is None or 'forward' in vars(m) or getattr(m,'cpu_offload',False):return False
    if type(m) is GatedMLP:
        return m.num_slices==1 and m.out_dtype==torch.float32
    return (type(m) is BlockSparseMLP and getattr(m,'_native_hy4_tp_latent',False)
            and m.is_quantized and not m.config.infer_params.no_reconstruct
            and m.routing_fn is routing_dots and getattr(m.bc,'prepared_storage_count',0)>0
            and m.router_type=='dots' and m.routing_device is None and not m.bc_sh_exp
            and m.cpu_split_first is None and not m.alt_residual_channel
            and m.router_pre_norm is None and m.routed_pre_norm is None
            and m.routed_post_norm is None and m.shared_experts_post_norm is None
            and m.shared_gate is None and m.shared_experts is not None
            and not m.latent_in.lora_a_tensors and not m.latent_out.lora_a_tensors
            and _region_eligible(m.shared_experts))


def _guard(block, sites, x, region):
    # Resolve the object graph once. Compiled checks verify live identities,
    # layouts, scalar settings, execution thread/stream and the backend binding.
    attributes=[];tensors=[];seen=set();norm_keys=[]
    def snapshot(obj):
        if id(obj) in seen or not hasattr(obj,'__dict__'):return
        seen.add(id(obj))
        for name,value in vars(obj).items():
            if isinstance(value,torch.Tensor):
                attributes.append((obj,name,True));tensors.append(value)
            elif isinstance(value,(int,float,str,bool,type(None),torch.dtype,torch.device)):
                attributes.append((obj,name,False))
            elif name in ('inner','bc','routing_cfg','experts_cfg','latent_in','latent_out','shared_experts','routing_gate'):
                attributes.append((obj,name,True));snapshot(value)
        if hasattr(obj,'forward'):attributes.append((obj,'forward',False))
        if hasattr(obj,'lora_a_tensors'):attributes.append((obj,'lora_a_tensors',False))
    for name in ('attn','mlp','attn_hc','mlp_hc','attn_norm','mlp_norm','attn_post_norm','mlp_post_norm','_native_tp_backend'):
        attributes.append((block,name,True))
    for name in ('device','attn_resid_scalar','mlp_resid_scalar','layer_scalar_f'):
        attributes.append((block,name,False))
    for name in ('device','tp_reduce','tp_owner','num_q_heads','out_dtype','forward'):
        attributes.append((block.attn,name,False))
    backend=block._native_tp_backend
    for name in ('native_fp32_reduce','device','active_devices','ptr_g','dev_g','dev_b','dev_ll',
                 'shbuf_size','all_reduce','broadcast'):
        attributes.append((backend,name,name=='active_devices'))
    attributes.append((backend,'abort_flag',True));tensors.append(backend.abort_flag)
    for h,n,p in sites:
        start=len(attributes)
        for obj in (h,n,p):snapshot(obj)
        # Keep all physical bindings, but only fingerprint the executed
        # HC/norm contract. Module bookkeeping is not a graph dependency.
        del attributes[start:]
        for owner,names,identity in (
            (h,'device comb carry_pre hc_mult hidden_size post_scale sinkhorn_iters '
               'rms_eps hc_eps post_eps mix_norm apply_',False),
            (h,'fn fn_h base scale',True),
        ):
            attributes.extend((owner,name,identity) for name in names.split())
        for norm in (n,p):
            names=('device groups span_heads unweighted skip_mm_embeddings '
                   'constant_bias constant_scale rms_norm_eps key forward')
            attributes.extend((norm,name,False) for name in names.split())
            attributes.append((norm,'weight',True))
        norm_keys.extend((n.key,p.key))
        if region:tensors.extend(h.ws_cache[1])
    if region:
        start=len(attributes)
        for module in block.mlp:snapshot(module)
        # Imported dense/shared children are held in operator lists rather than
        # Module.modules. Their eager capture still reads live tensor bindings.
        latent=getattr(block.mlp,'_native_hy4_tp_latent',False)
        for dense in ((block.mlp.shared_experts,) if latent else (block.mlp,)):
            for group in ('gates','ups','downs','multi_gu'):
                for module in getattr(dense,group,()):snapshot(module)
        del attributes[start:]
        from .native_regions import mlp_bindings
        mlp_bindings(block.mlp,attributes,tensors,rows=x.shape[0])
        attributes.append((block.mlp,'_native_hy4_tp_latent',False))
        # The routed BC owns the allocations named by its immutable coop_p.
        # Replacing that handle invalidates this guard. Python expert tensor
        # metadata is not consulted by the qualified fused decode operation.
    guard=native_plan.ext.NativeModuleGuard(attributes,tensors,x,list(ABSENT),list(FALSE),norm_keys)
    guard.require_parameter('backend',block._native_tp_backend)
    lease=getattr(block._native_tp_backend,'native_resource',None)
    if lease is not None:guard.require_resource(lease)
    return guard


def _build_region(block,sites,x):
    from .native_regions import capture
    from .mlp import GatedMLP
    ext=native_plan.ext;backend=block._native_tp_backend
    class EagerMLP:
        def __init__(self,bc):self.bc=bc
        def run_bszN(self,a,b):ext.native_mlp_eager(self.bc,a,b)
    mlp=copy.copy(block.mlp)
    if type(mlp) is GatedMLP:mlp.bc=EagerMLP(mlp.bc)
    else:
        mlp.shared_experts=copy.copy(mlp.shared_experts)
        mlp.shared_experts.bc=EagerMLP(mlp.shared_experts.bc)
    residual=x.clone();boundary=torch.zeros(x.shape[:2]+(3072,),device=x.device,dtype=torch.float32)
    state={}
    def begin():
        post,_,y,_=block.attn_hc.mix_norm(residual,{},block.attn_norm)
        state['post']=post.clone();state['normalized']=block.attn_norm.forward(y,{},out_dtype=torch.half)
    def tail(transport=backend):
        y=block.attn_post_norm.forward(boundary,{},out_dtype=torch.float32)
        block.attn_hc.apply_(residual,y,state['post'],None,{})
        post,_,y,_=block.mlp_hc.mix_norm(residual,{},block.mlp_norm);post=post.clone()
        y=block.mlp_norm.forward(y,{},out_dtype=torch.half)
        y=mlp.forward(y,{'backend':transport})
        y=block.mlp_post_norm.forward(y,{},out_dtype=torch.float32)
        block.mlp_hc.apply_(residual,y,post,None,{})
    from ..model.model_tp_backend import TPBackendNull
    local=TPBackendNull();local.active_devices=backend.active_devices
    graphs=capture((begin,tail),x.device,warmup_functions=(begin,lambda:tail(local)))
    plan=ext.NativeCapturedBlock(*graphs,residual,boundary,state['normalized'])
    guard=_guard(block,sites,x,True)
    plan.require_resource(backend.native_resource)
    plan.retain((guard,mlp,backend,state))
    return guard,plan


def get_native_block(block,x,params):
    if not (native_plan.enabled and native_hy4.enabled and native_hy4.graphs_enabled
            and native_hy4.available and getattr(native_plan.ext,'native_guard_parameter_abi',0)==1):return None
    key=(x.device,tuple(x.shape),threading.get_ident())
    entry=block._native_tp_plans.get(key)
    if entry is not None:
        if entry[0].check(x,params):return entry[1]
        # Capture is a transient ineligible invocation, not a stale binding.
        # Eviction can drain the executor's stream and invalidate an enclosing
        # capture, so keep the cached owner alive until ordinary execution.
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():return None
        del block._native_tp_plans[key]
    sites=_qualify(block,x,params)
    lease=getattr(block._native_tp_backend,'native_resource',None)
    if sites is None or (lease is not None and not lease.alive):
        block._native_tp_stats['fallbacks']['ineligible HY4 invocation']+=1
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():return None
        region=(native_hy4.regions_enabled and lease is not None
                and not any(name in vars(block._native_tp_backend) for name in ('all_reduce','broadcast'))
                and getattr(native_plan.ext,'native_region_abi',0)==1
                and getattr(native_plan.ext,'native_moe_prepared_storage_abi',0)==1
                and torch.version.hip is None and _region_eligible(block.mlp))
        entry=(_build_region(block,sites,x) if region else
               (_guard(block,sites,x,False),native_hy4.IdentityHCPlan(sites,*x.shape[:2])))
        block._native_tp_plans[key]=entry
        block._native_tp_stats['builds']+=1
        return entry[1]
