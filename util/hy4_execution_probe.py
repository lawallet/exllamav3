"""Disposable larger-region and low-overhead host timing experiments."""
from collections import defaultdict
import time
import torch


class Region:
    def __init__(self, block, x):
        from exllamav3.ext import exllamav3_ext as ext
        from exllamav3.modules.mlp import GatedMLP
        self.block=block
        self.x=x.clone()
        self.a=torch.zeros(x.shape[:2]+(3072,),device=x.device,dtype=torch.float)
        self.y=None;self.post=None
        self.graphs=[]
        # Flatten the unchanged dense/shared-expert launch sequence. The old
        # attempt at nesting graph executables failed on this WDDM runtime.
        class Eager:
            def __init__(self,bc):self.bc=bc
            def run_bszN(self,x,out):ext.native_mlp_eager(self.bc,x,out)
        replaced=[]
        try:
            for m in (block.mlp,getattr(block.mlp,'shared_experts',None)):
                if isinstance(m,GatedMLP) and m.bc is not None:
                    replaced.append((m,m.bc));m.bc=Eager(m.bc)
            self.begin();self.end()
            self.begin();self.end()
            stream=torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(stream):
                for fn in (self.begin,self.end):
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g,stream=stream):fn()
                    self.graphs.append(g)
            torch.cuda.current_stream(x.device).wait_stream(stream)
        finally:
            for m,bc in replaced:m.bc=bc
        self.checked=False

    def begin(self):
        b=self.block
        post,_,y,_=b.attn_hc.mix_norm(self.x,{},b.attn_norm)
        self.post=post.clone()
        self.y=b.attn_norm.forward(y,{},out_dtype=torch.half)

    def end(self):
        b=self.block
        y=b.attn_post_norm.forward(self.a,{},out_dtype=torch.float)
        b.attn_hc.apply_(self.x,y,self.post,None,{})
        post,_,y,_=b.mlp_hc.mix_norm(self.x,{},b.mlp_norm)
        post=post.clone()
        y=b.mlp_norm.forward(y,{},out_dtype=torch.half)
        y=b.mlp.forward(y,{})
        y=b.mlp_post_norm.forward(y,{},out_dtype=torch.float)
        b.mlp_hc.apply_(self.x,y,post,None,{})

    def forward(self,x,params):
        b=self.block
        self.x.copy_(x);self.graphs[0].replay()
        self.a.copy_(b.attn.forward(self.y,params))
        self.graphs[1].replay()
        if not self.checked:
            ref=x.clone()
            p,_,y,_=b.attn_hc.mix_norm(ref,{},b.attn_norm)
            p=p.clone()
            y=b.attn_norm.forward(y,{},out_dtype=torch.half)
            assert torch.equal(y,self.y),(b.key,'begin')
            y=b.attn_post_norm.forward(self.a,{},out_dtype=torch.float)
            b.attn_hc.apply_(ref,y,p,None,{})
            p,_,y,_=b.mlp_hc.mix_norm(ref,{},b.mlp_norm);p=p.clone()
            y=b.mlp_norm.forward(y,{},out_dtype=torch.half)
            y=b.mlp.forward(y,{})
            y=b.mlp_post_norm.forward(y,{},out_dtype=torch.float)
            b.mlp_hc.apply_(ref,y,p,None,{})
            assert torch.equal(ref,self.x),(b.key,'region')
            self.checked=True
        x.copy_(self.x)
        return x


class PoolRegion:
    """Capture unchanged FP32 pool projections/norm/rope with dynamic positions."""
    def __init__(self,original,members,shift):
        self.original=original;self.members=members.clone()
        self.first=torch.zeros((),dtype=torch.long,device=members.device)
        self.shift=shift.clone() if shift is not None else None
        stream=torch.cuda.Stream(device=members.device)
        stream.wait_stream(torch.cuda.current_stream(members.device))
        with torch.cuda.stream(stream):
            self.body();self.body()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):self.body()
        torch.cuda.current_stream(members.device).wait_stream(stream)
        self.checked=False
    def body(self):self.output=self.original(self.members,self.first,None,self.shift)
    def run(self,members,first,shift):
        self.members.copy_(members);self.first.fill_(first)
        if shift is not None:self.shift.copy_(shift)
        self.graph.replay()
        if not self.checked:
            assert torch.equal(self.output,self.original(members,first,None,shift)),'pool graph parity'
            self.checked=True
        return self.output


class EngramRegion:
    def __init__(self,original,x,emb):
        self.original=original;self.x=x.clone();self.emb=emb.clone()
        stream=torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            self.body();self.body();self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):self.body()
        torch.cuda.current_stream(x.device).wait_stream(stream);self.checked=False
    def body(self):self.delta,_=self.original(self.x,self.emb,{})
    def run(self,x,emb):
        self.x.copy_(x);self.emb.copy_(emb);self.graph.replay()
        if not self.checked:
            actual=self.delta.clone();expected,_=self.original(x,emb,{})
            assert torch.equal(actual,expected),'Engram GPU region parity'
            self.checked=True
        return self.delta,None


def install(model,draft=None,instrument_mlp=True):
    from exllamav3.modules.transformer import TransformerBlock
    from exllamav3.modules.mla_attn import MLAttention
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.mlp import GatedMLP
    from exllamav3.modules.ple import PLELayer
    restores=[];regions={};pools={};engrams={};stats=defaultdict(lambda:[0,0,0]);stack=[]
    state=dict(timing=False,region=False,pool=False,engram=False,forwards=0,region_calls=0,pool_calls=0,engram_calls=0)
    from util.hy4_tiled_probe import install as install_tiled
    close_tiled=install_tiled(state,model)
    # Disposable feasibility test: 9..18-row stock assignment/fused-expert
    # lowering, without claiming the production small-row guard covers it.
    from exllamav3.modules import native_regions as region_lowering
    original_eligible=region_lowering.eligible_mlp
    def eligible(m,rows):
        if state.get('wide_regions') and 8<rows<=18:
            if isinstance(m,GatedMLP):return original_eligible(m,8)
            return (original_eligible(m,8) and m.fused_mode_buffers is not None
                    and m.fused_rows>=rows and m.num_local_experts==m.num_experts)
        return original_eligible(m,rows)
    restores.append((region_lowering,'eligible_mlp',original_eligible))
    region_lowering.eligible_mlp=eligible
    from util.hy4_indexer_probe import install as install_indexer
    install_indexer(model,state,restores)
    from util.hy4_stateful_probe import install as install_stateful
    install_stateful(model,draft,state,restores)
    def wrap(obj,name,label):
        original=getattr(obj,name)
        def timed(*args,**kwargs):
            if not state['timing']:return original(*args,**kwargs)
            frame=[time.perf_counter_ns(),0];stack.append(frame)
            try:return original(*args,**kwargs)
            finally:
                elapsed=time.perf_counter_ns()-frame[0];stack.pop()
                r=stats[label];r[0]+=1;r[1]+=elapsed;r[2]+=elapsed-frame[1]
                if stack:stack[-1][1]+=elapsed
        restores.append((obj,name,original));setattr(obj,name,timed)
    seen=set()
    for owner,label in ((model,'target'),(draft,'draft')):
        if owner is None:continue
        wrap(owner,'forward',label+'.forward')
        for name in ('sample_from_state','block_selection','lm_head_argmax'):
            if hasattr(owner,name):wrap(owner,name,label+'.'+name)
        for m in owner:
            if id(m) in seen:continue
            seen.add(id(m))
            if isinstance(m,TransformerBlock):wrap(m,'forward',label+'.block')
            elif isinstance(m,MLAttention):
                wrap(m,'forward',label+'.attention')
                for name in ('_indexer_update','_selection','bc_mla_step','_kpool_proj'):
                    if hasattr(m,name):wrap(m,name,label+'.'+name)
            elif isinstance(m,BlockSparseMLP) and instrument_mlp:wrap(m,'forward',label+'.latent_moe')
            elif isinstance(m,GatedMLP) and instrument_mlp:wrap(m,'forward',label+'.dense_mlp')
            elif isinstance(m,PLELayer):
                wrap(m,'forward',label+'.engram')
                original=m.forward_streams_reference
                def engram(x,emb,params,conv_state=None,m=m,original=original):
                    if (not state['engram'] or tuple(x.shape[:2])!=(1,1) or conv_state is not None
                        or not m.stateless or m.conv_kernel_size):
                        return original(x,emb,params,conv_state)
                    key=(m.key,tuple(x.shape),tuple(emb.shape))
                    if key not in engrams:engrams[key]=EngramRegion(original,x,emb)
                    state['engram_calls']+=1
                    return engrams[key].run(x,emb)
                restores.append((m,'forward_streams_reference',original));m.forward_streams_reference=engram
    for block in model.modules:
        if not getattr(block,'attn_hc',None):continue
        original=block.forward
        def forward(x,params,out_dtype=None,b=block,original=original):
            if (not state['region'] or tuple(x.shape[:2])!=(1,1) or params.get('prefill')
                or params.get('export_states') is not None or out_dtype is not None):
                return original(x,params,out_dtype)
            if b.key not in regions:regions[b.key]=Region(b,x)
            state['region_calls']+=1
            return regions[b.key].forward(x,params)
        restores.append((block,'forward',original));block.forward=forward
        a=block.attn
        if a.indexer_mode=='full' and a.index_kpool_mode=='proj':
            original=a._kpool_proj
            def pool(members,first_pool,inv_freq=None,shift=None,a=a,original=original):
                if (not state['pool'] or inv_freq is not None or not 1<=members.shape[0]<=2
                    or not members.is_contiguous()):
                    return original(members,first_pool,inv_freq,shift)
                key=(a.key,tuple(members.shape),shift is not None)
                if key not in pools:pools[key]=PoolRegion(original,members,shift)
                state['pool_calls']+=1
                return pools[key].run(members,first_pool,shift)
            restores.append((a,'_kpool_proj',original));a._kpool_proj=pool
    def start(spec):
        state['tiled_merge']=spec.get('tiled_merge',False)
        state['own_expand']=spec.get('own_expand',False);state['own_expand_calls']=0
        if state.get('wide_regions',False)!=spec.get('wide_regions',False):
            for block in model.modules:getattr(block,'_native_hy4',{}).clear()
        state['wide_regions']=spec.get('wide_regions',False)
        stats.clear();state.update(timing=spec.get('host_timing',False),region=spec.get('region',False),
                                  pool=spec.get('pool_graph',False),engram=spec.get('engram_graph',False),
                                  indexer=spec.get('indexer_expand',False),indexer_calls=0,
                                  index_update=spec.get('index_update',False),index_update_calls=0,
                                  draft_correct=spec.get('draft_correct',False),draft_correct_calls=0,
                                  region_calls=0,pool_calls=0,engram_calls=0)
    def snapshot():
        return dict(own_expand_calls=state.get('own_expand_calls',0),host={k:dict(calls=v[0],inclusive_ms=v[1]/1e6,exclusive_ms=v[2]/1e6) for k,v in stats.items()},
                    index_update_calls=state.get('index_update_calls',0),draft_correct_calls=state.get('draft_correct_calls',0),
                    indexer_calls=state.get('indexer_calls',0),regions=len(regions),checked=sum(r.checked for r in regions.values()),calls=state['region_calls'],
                    pools=len(pools),pools_checked=sum(p.checked for p in pools.values()),pool_calls=state['pool_calls'],
                    engrams=len(engrams),engrams_checked=sum(p.checked for p in engrams.values()),engram_calls=state['engram_calls'])
    def close():
        for obj,name,value in reversed(restores):setattr(obj,name,value)
        close_tiled()
    return start,snapshot,close
