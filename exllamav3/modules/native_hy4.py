"""Compiled identity-HC stages and optional stateless MLP execution regions.

The fallback stage plan patches changing caller storage directly. Larger plans
own a private residual until block completion. Stateful attention, cache updates
and speculative state exports remain upstream boundaries in either mode.
"""
import math
import os
import threading
import torch
from . import native_plan
from .hyperconnections import HyperConnection
from .rmsnorm import RMSNorm

enabled = os.environ.get('EXL3_NATIVE_HY4_GRAPHS', '1') != '0'
graphs_enabled = os.environ.get('EXL3_GRAPHS', '1') != '0'
compiled_guards_enabled = os.environ.get('EXL3_NATIVE_HY4_COMPILED_GUARDS', '1') != '0'
regions_enabled = os.environ.get('EXL3_NATIVE_HY4_REGIONS', '1') != '0'
available = getattr(native_plan.ext, 'native_identity_hc_abi', None) == 1


def register_block(block):
    if (getattr(block.config, 'arch_string', None) == 'HYV4FlashForConditionalGeneration'
        and type(block.attn_hc) is HyperConnection and type(block.mlp_hc) is HyperConnection
        and not block.attn_hc.comb and not block.mlp_hc.comb):
        block._native_plan_get = get_native_block


def get_native_block(block, x, params):
    if not (native_plan.enabled and enabled and graphs_enabled and available):
        return None
    if compiled_guards_enabled and x.ndim == 4:
        key = (x.device, x.shape[0], x.shape[1], threading.get_ident())
        cached = getattr(block, '_native_hy4', {}).get(key)
        if cached is not None:
            if cached[2].check(x, params):
                return cached[1]
            # A binding/layout/configuration changed, or the execution stream
            # changed. Requalify before making any graph or residual mutation.
            del block._native_hy4[key]
    if (x.ndim != 4 or not 1 <= x.shape[0] <= 3 or not 1 <= x.shape[1] <= 6
        or tuple(x.shape[2:]) != (4, 3072) or x.dtype != torch.float32
        or not x.is_cuda or not x.is_contiguous()
        or any(k in params for k in ('capture', 'quant_preserve', 'backend', 'loras',
                                     'ovr', 'reconstruct', 'activate_all_experts'))
        or any(params.get(k) for k in ('prefill', 'tp_warmup', 'autosplit_measure', 'layer_instance'))):
        return None
    from .mla_attn import MLAttention
    from .mlp import GatedMLP
    from .block_sparse_mlp import BlockSparseMLP
    if (getattr(block.config, 'arch_string', None) != 'HYV4FlashForConditionalGeneration'
        or type(block.attn) is not MLAttention or getattr(block.attn, 'tp_mode', False)
        or type(block.mlp) not in (GatedMLP, BlockSparseMLP)
        or getattr(block.mlp, 'tp_reduce', False) or getattr(block.mlp, 'cpu_offload', False)
        or block.attn.out_dtype != torch.float32
        or (type(block.mlp) is GatedMLP and block.mlp.out_dtype != torch.float32)
        or any(getattr(block, k) is not None for k in ('attn_resid_scalar', 'mlp_resid_scalar', 'layer_scalar_f'))):
        return None
    sites = ((block.attn_hc, block.attn_norm, block.attn_post_norm),
             (block.mlp_hc, block.mlp_norm, block.mlp_post_norm))
    if any(type(h) is not HyperConnection or type(n) is not RMSNorm or type(p) is not RMSNorm
           for h, n, p in sites):
        return None
    if any(m.device is None or torch.device(m.device) != x.device for m in
           (block, block.attn, block.mlp, *(m for site in sites for m in site))):
        return None
    signature = []
    for h, n, p in sites:
        if (h.comb or h.carry_pre or h.hc_mult != 4 or h.hidden_size != 3072
            or h.post_scale != 2.0 or h.sinkhorn_iters != 0
            or any(not math.isfinite(v) or v <= 0 for v in (h.rms_eps, h.hc_eps, h.post_eps))):
            return None
        for norm in (n, p):
            if (norm.groups != 1 or norm.span_heads or norm.unweighted
                or norm.skip_mm_embeddings
                or norm.constant_bias != 0 or norm.constant_scale != 1
                or not math.isfinite(norm.rms_norm_eps) or norm.rms_norm_eps <= 0
                or norm.key in params.get('export_state_norm_keys', ())):
                return None
        weights = (h.fn, h.base, h.scale, n.weight, p.weight)
        if any(t is None or t.device != x.device or not t.is_contiguous() for t in weights):
            return None
        if (h.fn.shape != (8, 12288) or h.fn.dtype != torch.float32
            or h.base.shape != (8,) or h.base.dtype != torch.float32
            or h.scale.shape != (2,) or h.scale.dtype != torch.float32
            or any(t.shape != (3072,) or t.dtype not in (torch.float16, torch.bfloat16)
                   for t in (n.weight, p.weight))):
            return None
        if h.fn_h is not None and (h.fn_h.shape != h.fn.shape or h.fn_h.dtype != torch.float16
                                  or h.fn_h.device != x.device or not h.fn_h.is_contiguous()):
            return None
        signature.extend((id(t), t.data_ptr()) for t in (*weights, h.fn_h) if t is not None)
        signature.extend((h.rms_eps, h.hc_eps, h.post_eps, n.rms_norm_eps, p.rms_norm_eps))
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream(x.device).cuda_stream
        key = (x.device, x.shape[0], x.shape[1], threading.get_ident())
        cached = block._native_hy4.get(key)
        if (cached is not None and cached[0] == tuple(signature) and cached[3] == stream
            and (not getattr(cached[1],'complete_mlp',False) or cached[2].check(x,params))):
            return cached[1]
        # Same precision conversion as the stock small-row identity path.
        if any(h.fn_h is None for h, _, _ in sites):
            for h, _, _ in sites:
                if h.fn_h is None:
                    h.fn_h = h.fn.half()
            return get_native_block(block, x, params)
        from .native_regions import eligible_mlp, build_block
        region = (regions_enabled and getattr(native_plan.ext,'native_region_abi',None)==1
                  and eligible_mlp(block.mlp, x.shape[0] * x.shape[1]))
        if region and any(k in params for k in ('capture_sens','capture_qmaps','capture_only','moe_affinity','q_mlp_slice')):
            return None
        plan = build_block(block, x) if region else IdentityHCPlan(sites, x.shape[0], x.shape[1])
        guard = _binding_guard(block, sites, x, region)
        if region:plan.retain(guard)
        block._native_hy4[key] = (tuple(signature), plan, guard, stream)
        return plan


def _binding_guard(block, sites, x, region=False):
    attributes=[]
    def attrs(owner, names, identity=False):
        attributes.extend((owner, name, identity) for name in names.split())
    attrs(block, 'config attn mlp attn_hc mlp_hc attn_norm mlp_norm attn_post_norm mlp_post_norm', True)
    attrs(block, 'device attn_resid_scalar mlp_resid_scalar layer_scalar_f')
    attrs(block.config, 'arch_string')
    attrs(block.attn, 'device tp_mode out_dtype')
    attrs(block.mlp, 'device tp_reduce cpu_offload out_dtype')
    tensors=[];norm_keys=[]
    if region:
        from .native_regions import mlp_bindings
        mlp_bindings(block.mlp, attributes, tensors,x.shape[0]*x.shape[1])
    for h,n,p in sites:
        if region:
            # The last-shape HC workspace cache is mutable. Pin the exact
            # captured scratch independently of later shape changes and global
            # cache eviction; the executor retains this guard until teardown.
            assert h.ws_cache is not None
            tensors.extend(h.ws_cache[1])
        attrs(h, 'device comb carry_pre hc_mult hidden_size post_scale sinkhorn_iters rms_eps hc_eps post_eps')
        attrs(h, 'fn fn_h base scale', True)
        tensors.extend((h.fn,h.fn_h,h.base,h.scale))
        for norm in (n,p):
            attrs(norm, 'device groups span_heads unweighted skip_mm_embeddings constant_bias constant_scale rms_norm_eps key')
            attrs(norm, 'weight', True);tensors.append(norm.weight);norm_keys.append(norm.key)
    return native_plan.ext.NativeModuleGuard(attributes,tensors,x,
        ['capture','quant_preserve','backend','loras','ovr','reconstruct','activate_all_experts'] +
        (['capture_sens','capture_qmaps','capture_only','moe_affinity','q_mlp_slice'] if region else []),
        ['prefill','tp_warmup','autosplit_measure','layer_instance'],norm_keys)


def IdentityHCPlan(sites, batch, query):
    return native_plan.ext.BC_IdentityHCPlan(
        [[h.fn_h,h.base,h.scale,n.weight,p.weight] for h,n,p in sites],
        [[h.rms_eps,h.hc_eps,h.post_eps,n.rms_norm_eps,p.rms_norm_eps] for h,n,p in sites],
        batch,query)


