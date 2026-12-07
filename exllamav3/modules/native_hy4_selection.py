"""Exact HY4 own-pool expansion and compiled two-tile merge regions.

The scorer and both top-k algorithms are unchanged. Only the eager tensor
composition between per-tile selection and pool expansion is captured. The
integer expansion kernel preserves the query's own raw pool exactly. Region
inputs are copied into owned storage; no cache-plane or shared scratch pointer
is captured. Other geometries and invocation modes use the upstream method.
"""
import os
import threading
import weakref
import torch
import triton
import triton.language as tl
from . import native_plan
from .native_regions import capture
from .native_hy4_aux import _absent, _cache, _blocked

enabled=os.environ.get('EXL3_NATIVE_HY4_TILE_MERGE','1')!='0'
expand_enabled=os.environ.get('EXL3_NATIVE_HY4_POOL_EXPAND','1')!='0'
_graphs=os.environ.get('EXL3_GRAPHS','1')!='0'


@triton.jit(do_not_specialize=['position'])
def _own_pool_expand(selected,out,position,BLOCK:tl.constexpr):
    column=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    pool=tl.load(selected+column//4,mask=column<2044,other=-1)
    value=tl.where(pool>=0,pool*4+column%4,-1)
    count=position%4+1;start=position+1-count;tail=column-2044
    value=tl.where(tail>=0,tl.where(tail<count,start+tail,-1),value)
    tl.store(out+column,value,mask=column<2048)


class PoolExpansion:
    """Integer-only own-pool expansion; outputs own their storage."""
    def __init__(self,device):self.device=torch.device(device);self.replays=0
    def run(self,selected,position):
        if (selected.device!=self.device or selected.dtype!=torch.int32
            or selected.ndim!=2 or selected.shape[0]!=1 or not 511<=selected.shape[1]<=512
            or not selected.is_contiguous() or not isinstance(position,int) or not 0<=position<2**31-4):
            raise ValueError('Native pool expansion: incompatible input')
        out=torch.empty((1,2048),device=self.device,dtype=torch.int32)
        with torch.cuda.device(self.device):
            _own_pool_expand[(8,)](selected,out,position,BLOCK=256,num_warps=4)
        self.replays+=1
        return out


def _merge_values(values,indices,previous_scores,previous_indices,offset,k):
    tile_scores=values.gather(1,indices.clamp_min(0).long())
    tile_scores=tile_scores.masked_fill(indices<0,-float('inf'))
    tile_indices=torch.where(indices>=0,indices+offset,indices)
    candidates=torch.cat((previous_scores,tile_scores),dim=1)
    candidate_indices=torch.cat((previous_indices,tile_indices),dim=1)
    selected_scores,selection=candidates.topk(k,dim=1)
    return [selected_scores,candidate_indices.gather(1,selection)]


def merge(cache, sc, ti, old_scores, old_indices, offset, k):
    # dsa_indexer_scores returns the live prefix of a full-stride allocation.
    # Copy that bounded row so one graph serves all live lengths in a tile.
    width=sc.stride(0)
    if (sc.ndim!=2 or sc.shape[0]!=1 or sc.stride(1)!=1 or width<sc.shape[1]
        or (sc.storage_offset()+width)*sc.element_size()>sc.untyped_storage().nbytes()):
        raise ValueError('Native tile merge: invalid score backing')
    scores=sc.as_strided((1,width),sc.stride())
    key=('tile_merge',sc.device,width,tuple(ti.shape),tuple(old_scores.shape),offset,k,
         threading.get_ident(),torch.cuda.current_stream(sc.device).cuda_stream)
    entry=cache.get(key)
    region=entry[1] if entry is not None else None
    if region is None:
        inputs=[v.clone() for v in (scores,ti,old_scores,old_indices)];state={}
        def body():
            state['out']=_merge_values(*inputs,offset,k)
        graph,=capture([body],sc.device)
        region=native_plan.ext.NativeCapturedRegion(graph,inputs,state['out'])
        cache[key]=(None,region)
    return region.run([scores,ti,old_scores,old_indices])


def register(m):
    from .mla_attn import MLAttention
    if type(m) is not MLAttention or m.indexer_mode!='full':return
    original=MLAttention._indexer_topk_kpool;ref=weakref.ref(m)
    def select(x,params,q_resid,bsz,seqlen,host_seqlens,k_idx_chunk=None,idx_pool=None,
               pool_plane=None,block_table=None,position=0,positions=None,position_ids=None,inv_freq=None):
        from . import mla_attn
        from .attention_fn.dsa_triton import dsa_indexer_scores,dsa_debug_bounds
        owner=ref()
        def stock():return original(owner,x,params,q_resid,bsz,seqlen,host_seqlens,
            k_idx_chunk,idx_pool,pool_plane,block_table,position,positions,position_ids,inv_freq)
        if ((not enabled and not expand_enabled) or not _graphs or not native_plan.enabled or dsa_debug_bounds
            or bsz not in (1,2,3) or seqlen!=1 or len(host_seqlens)!=bsz
            or mla_attn._score_tile!=32768 or owner.index_kpool!=4
            or not owner.index_kpool_own or owner.index_kpool_mode!='proj' or owner.index_topk!=2048
            or pool_plane is None or block_table is None or not x.is_cuda
            or _blocked(owner,params)
            or any(params.get(k) for k in ('prefill','tp_warmup','autosplit_measure'))):return stock()
        if any(not isinstance(pos,int) or not 0<=pos<2**31-4 for pos in host_seqlens):return stock()
        counts=[pos//4 for pos in host_seqlens]
        count=max(counts)
        if (any(not 511<=n<=65536 for n in counts) or (min(counts)<=32768 and not expand_enabled)
            or pool_plane.ndim!=3 or not pool_plane.is_contiguous()
            or pool_plane.device!=x.device or block_table.device!=x.device
            or pool_plane.dtype!=torch.half or block_table.dtype!=torch.int32
            or block_table.ndim!=2 or block_table.shape[0]!=bsz or not block_table.is_contiguous()
            or pool_plane.shape[1]<=0 or pool_plane.shape[2]!=owner.index_head_dim
            or count>pool_plane.shape[0]*pool_plane.shape[1]
            or count>block_table.shape[1]*pool_plane.shape[1]
            or 32768%pool_plane.shape[1]):return stock()
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():return stock()
        from ..util.tensor import g_tensor_cache
        ext=native_plan.ext;dev=x.device;heads=owner.index_n_heads;dim=owner.index_head_dim
        q=owner.idx_wq_b.forward(q_resid,params).view(bsz,1,heads,dim).contiguous()
        weights=owner.idx_weights.forward(x,params)
        owner._indexer_rope_(q,position,positions,position_ids,inv_freq,trailing=True)
        epp=pool_plane.shape[1];k=511;stride=32768
        score_backing=g_tensor_cache.get(dev,(256*stride,),torch.half,'dsa_stile')
        cache=_cache(owner)
        outputs=[]
        for b,(pos,count) in enumerate(zip(host_seqlens,counts)):
            def score(offset,end):
                table=block_table[b]
                if offset:table=table[offset//epp:-(-end//epp)]
                return dsa_indexer_scores(q[b],weights[b],pool_plane.view(-1,dim),pos-1-offset*4,4,
                    end-offset,scores=score_backing[:stride].view(1,stride),block_table=table,epp=epp)
            if count<=stride:
                sc=score(0,count)
                pool_indices=torch.empty((1,512),dtype=torch.int32,device=dev)
                ext.dsa_topk(sc,pool_indices,k,None,0)
                pool_indices=pool_indices[:,:k]
            else:
                index_backing=g_tensor_cache.get(dev,(256*512,),torch.int32,'dsa_itile')
                run_scores=torch.full((1,k),-float('inf'),dtype=torch.half,device=dev)
                run_indices=torch.full((1,k),-1,dtype=torch.int32,device=dev)
                for offset in (0,stride):
                    end=min(offset+stride,count);sc=score(offset,end)
                    selected=min(k,end-offset);padded=-(-selected//32)*32
                    indices=index_backing[:padded].view(1,padded)
                    ext.dsa_topk(sc,indices,selected,None,0)
                    if enabled:run_scores,run_indices=merge(cache,sc,indices,run_scores,run_indices,offset,k)
                    else:run_scores,run_indices=_merge_values(sc,indices,run_scores,run_indices,offset,k)
                pool_indices=torch.where(run_scores>-float('inf'),run_indices,run_indices.new_full((),-1))
            if expand_enabled:
                key=('pool_expand',dev)
                if key not in cache:cache[key]=(None,PoolExpansion(dev))
                outputs.append(cache[key][1].run(pool_indices,pos))
                continue
            expanded=(pool_indices.unsqueeze(-1)*4+torch.arange(4,dtype=torch.int32,device=dev)).flatten(1)
            expanded=torch.where(pool_indices.unsqueeze(-1).expand(-1,-1,4).flatten(1)>=0,
                                 expanded,expanded.new_full((),-1))
            output=torch.full((1,2048),-1,dtype=torch.int32,device=dev)
            output[:,:2044]=expanded
            q_pos=pos+torch.arange(1,device=dev)
            tail_count=q_pos.remainder(4)+1;tail_start=q_pos+1-tail_count
            offsets=torch.arange(4,device=dev)
            tail=tail_start.unsqueeze(1)+offsets.unsqueeze(0)
            tail=torch.where(offsets.unsqueeze(0)<tail_count.unsqueeze(1),tail,tail.new_full((),-1))
            output[:,2044:2048]=tail.int()
            outputs.append(output)
        return outputs[0] if bsz==1 else torch.cat(outputs,dim=0)
    m._indexer_topk_kpool=select
