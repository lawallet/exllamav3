"""Capture-time lowering for owned native execution regions.

Python resolves the existing exact operator sequence once. Native executors own
the graph and allocator pool and perform all steady-state binding copies and
launches. Stateful attention, cache writes and exports remain explicit boundaries.
"""
import copy
import os
import torch
from . import native_plan

wide_enabled=os.environ.get('EXL3_NATIVE_HY4_WIDE_REGIONS','1')!='0'


def capture(functions, device, *, warmup_functions=None):
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graphs = []
    with torch.cuda.stream(stream):
        # Distributed regions may warm local kernels with a null transport.
        # Recording a real collective is safe; executing extra warmup
        # collectives would desynchronize a rank using the eager fallback.
        for fn in functions if warmup_functions is None else warmup_functions:
            fn(); fn()
        for fn in functions:
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=stream):
                fn()
            graphs.append(graph)
    torch.cuda.current_stream(device).wait_stream(stream)
    return graphs


def eligible_mlp(m, rows):
    from .mlp import GatedMLP
    from .block_sparse_mlp import BlockSparseMLP, FUSED_DET
    from .multilinear import MultiLinear
    from .linear import Linear
    from .quant import LinearEXL3
    wide=rows>8
    if (not 1 <= rows <= 18 or m.bc is None or m.tp_reduce or 'forward' in vars(m)
        or (wide and (not wide_enabled or getattr(native_plan.ext,'native_guard_sequence_abi',None)!=1))):
        return False
    if type(m) is GatedMLP:
        return (m.num_slices == 1 and m.out_dtype == torch.float32 and (not wide or (
            type(m.multi_gu) is list and len(m.multi_gu)==1 and type(m.multi_gu[0]) is MultiLinear
            and type(m.downs) is list and len(m.downs)==1 and type(m.downs[0]) is Linear
            and type(m.downs[0].inner) is LinearEXL3 and not m.downs[0].lora_a_tensors
            and not m.config.infer_params.no_reconstruct
            and 'forward' not in vars(m.downs[0]) and 'forward' not in vars(m.downs[0].inner))))
    if type(m) is not BlockSparseMLP:
        return False
    if wide:
        from .block_sparse_mlp_routing import routing_dots
        if (not FUSED_DET or m.fused_mode_buffers is None or m.fused_rows<rows
            or m.num_local_experts!=m.num_experts or m.intermediate_size<=0 or rows<m.f_threshold
            or m.routing_fn is not routing_dots or m.routing_gate is None or m.tid2eid is not None
            or m.routing_first not in (None,0)
            or any(type(v) is not MultiLinear for v in (m.multi_gate,m.multi_up,m.multi_down))):return False
    return (m.latent_in is not None and m.latent_out is not None
            and not m.config.infer_params.no_reconstruct and m.is_quantized
            and not m.latent_in.lora_a_tensors and not m.latent_out.lora_a_tensors
            and m.router_type == 'dots' and m.routing_device is None
            and not m.cpu_offload and m.cpu_split_first is None
            and not m.alt_residual_channel and not m.bc_sh_exp
            and m.router_pre_norm is None and m.routed_pre_norm is None
            and m.routed_post_norm is None and m.shared_experts_post_norm is None
            and m.shared_gate is None and m.shared_experts is not None
            and eligible_mlp(m.shared_experts, rows))


def mlp_bindings(m, attributes, tensors, rows=8):
    """The objects read by each qualified decode/verification path.

    Expert weights/scratch are already owned by the immutable BC handle, as in
    stock fused decode. Wide regions also fingerprint the MultiLinear tables
    and dense/shared module sequences used by the deterministic all-fused path.
    Reload replaces that handle and invalidates this region before replay.
    """
    from .mlp import GatedMLP
    def names(owner, keys):
        for key in keys.split():
            value = getattr(owner, key, None)
            attributes.append((owner, key, not callable(value) and not isinstance(value, (int,float,str,bool,type(None),torch.dtype,torch.device))))
            if isinstance(value, torch.Tensor):
                tensors.append(value)
    def scalar_state(owner):
        names(owner,' '.join(k for k,v in vars(owner).items()
            if isinstance(v,(int,float,str,bool,type(None),torch.dtype,torch.device,torch.Tensor)) or k in ('inner','bc')))
    def linear_state(linear):
        attributes.append((linear,'lora_a_tensors',False))
        names(linear,'forward')
        scalar_state(linear);scalar_state(linear.inner)
        names(linear.inner,'forward')
    names(m, 'bc device tp_reduce out_dtype num_slices interm_div forward')
    if type(m) is GatedMLP:
        if rows>8:
            # Sequence fingerprints detect same-list member replacement as well
            # as rebinding, and pin every captured member until executor teardown.
            names(m,'multi_gu downs interm_dtype activation_fn activation_fn_call act_limit')
            names(m,'config');names(m.config,'infer_params');names(m.config.infer_params,'no_reconstruct')
            scalar_state(m.multi_gu[0]);linear_state(m.downs[0])
        return
    names(m, 'latent_in latent_out routing_cfg experts_cfg routing_fn routing_gate router_type routing_device '
          'cpu_offload cpu_split_first alt_residual_channel bc_sh_exp bc_routable '
          'router_pre_norm routed_pre_norm routed_post_norm shared_experts_post_norm shared_gate shared_experts '
          'hidden_size expert_size num_experts num_experts_per_tok f_threshold intermediate_size num_local_experts '
          'is_quantized support_quant_paths config')
    names(m.config, 'infer_params')
    names(m.config.infer_params, 'no_reconstruct')
    for cfg in (m.routing_cfg, m.experts_cfg):
        names(cfg, ' '.join(vars(cfg)))
    if rows>1:
        from .block_sparse_mlp_routing import _routing_buffers
        # The router's cached multi-row outputs are allocated outside the graph
        # pool. Retain them even if another model clears the shared tensor cache.
        tensors.extend(_routing_buffers(m.routing_cfg,rows,m.device))
    for linear in (m.latent_in, m.latent_out):
        linear_state(linear)
    if rows>8:
        from . import block_sparse_mlp as module
        from ..util.tensor import buffered_interleaved_arange
        names(module,'FUSED_DET')
        names(m,'multi_gate multi_up multi_down fused_mode_buffers fused_rows gated activation_fn_idx '
              'act_limit act_limit2 routing_first tid2eid')
        for owner in (m.multi_gate,m.multi_up,m.multi_down,m.fused_mode_buffers):scalar_state(owner)
        # This read-only constant comes from a shared cache outside Torch's graph
        # pool. Pin it independently of that cache's later eviction/teardown.
        tensors.append(buffered_interleaved_arange(rows,m.num_experts_per_tok,m.device))
    mlp_bindings(m.shared_experts, attributes, tensors,rows)


def build_block(block, x):
    from .mlp import GatedMLP
    ext = native_plan.ext
    # Capture a private shallow module view, never replace live model dispatch.
    # Dense/shared eager submission allows flattening existing nested graphs.
    class EagerMLP:
        def __init__(self, bc): self.bc = bc
        def run_bszN(self, x, out): ext.native_mlp_eager(self.bc, x, out)
    mlp = copy.copy(block.mlp)
    if type(mlp) is GatedMLP:
        mlp.bc = EagerMLP(mlp.bc)
    else:
        mlp.shared_experts = copy.copy(mlp.shared_experts)
        mlp.shared_experts.bc = EagerMLP(mlp.shared_experts.bc)
    residual = x.clone()
    boundary = torch.zeros(x.shape[:2] + (3072,), device=x.device, dtype=torch.float32)
    state = {}
    def begin():
        post, _, y, _ = block.attn_hc.mix_norm(residual, {}, block.attn_norm)
        state['post'] = post.clone()
        state['normalized'] = block.attn_norm.forward(y, {}, out_dtype=torch.half)
    def tail():
        y = block.attn_post_norm.forward(boundary, {}, out_dtype=torch.float32)
        block.attn_hc.apply_(residual, y, state['post'], None, {})
        post, _, y, _ = block.mlp_hc.mix_norm(residual, {}, block.mlp_norm)
        post = post.clone()
        y = block.mlp_norm.forward(y, {}, out_dtype=torch.half)
        y = mlp.forward(y, {})
        y = block.mlp_post_norm.forward(y, {}, out_dtype=torch.float32)
        block.mlp_hc.apply_(residual, y, post, None, {})
    graphs = capture((begin, tail), x.device)
    return ext.NativeCapturedBlock(*graphs, residual, boundary, state['normalized'])
