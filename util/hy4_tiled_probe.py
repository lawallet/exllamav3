"""Disposable exact capture of the upstream long-context tile merge."""
import inspect
import textwrap
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['position'])
def own_expand_kernel(selected,out,position,BLOCK:tl.constexpr):
    c=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    pool=tl.load(selected+c//4,mask=c<2044,other=-1)
    value=tl.where(pool>=0,pool*4+c%4,-1)
    count=position%4+1;start=position+1-count;tail=c-2044
    value=tl.where(tail>=0,tl.where(tail<count,start+tail,-1),value)
    tl.store(out+c,value,mask=c<2048)


def install(state,model):
    from exllamav3.modules.mla_attn import MLAttention
    from exllamav3.modules.native_regions import capture
    from exllamav3.ext import exllamav3_ext as ext
    original=MLAttention._indexer_topk_kpool
    cache={}
    def merge(sc,ti,run_scr,run_idx,t0,k_sel):
        # The scorer supplies a view into its fixed, fully allocated row stride.
        # Gather reads only top-k indices; padding beyond the live T is unused.
        sc=sc.as_strided((sc.shape[0],sc.stride(0)),sc.stride())
        key=(sc.device,tuple(ti.shape),tuple(run_scr.shape),t0,k_sel)
        region=cache.get(key)
        if region is None:
            inputs=[v.clone() for v in (sc,ti,run_scr,run_idx)];out={}
            def body():
                scores,indices,old_scr,old_idx=inputs
                t_scr=scores.gather(1,indices.clamp_min(0).long())
                t_scr=t_scr.masked_fill(indices<0,-float('inf'))
                t_idx=torch.where(indices>=0,indices+t0,indices)
                cand_scr=torch.cat((old_scr,t_scr),dim=1)
                cand_idx=torch.cat((old_idx,t_idx),dim=1)
                new_scr,sel=cand_scr.topk(k_sel,dim=1)
                out['values']=[new_scr,cand_idx.gather(1,sel)]
            graph,=capture([body],sc.device)
            region=ext.NativeCapturedRegion(graph,inputs,out['values']);cache[key]=region
        return region.run([sc,ti,run_scr,run_idx])
    source=textwrap.dedent(inspect.getsource(original))
    stock_source=source
    start=source.index('                    t_scr = sc.gather(')
    end=source.index('\n',source.index('                    run_idx = cand_idx.gather(1, sel)',start))
    source=source[:start]+'                    run_scr, run_idx = _probe_merge(sc, ti, run_scr, run_idx, t0, k_sel)'+source[end:]
    namespace=dict(original.__globals__,_probe_merge=merge)
    exec(compile(source,'<hy4_tiled_probe>','exec'),namespace)
    lowered=namespace[original.__name__]
    def expand(indices,out,position):
        own_expand_kernel[(8,)](indices,out,position,BLOCK=256,num_warps=4)
        state['own_expand_calls']=state.get('own_expand_calls',0)+1
    start=stock_source.index('                # Expand pools to raw token indices')
    end=stock_source.index('        return indices',start)
    expand_source=stock_source[:start]+'                _probe_expand(pool_idx, out_slab, host_seqlens[b] + r0)\n'+stock_source[end:]
    namespace=dict(original.__globals__,_probe_expand=expand)
    exec(compile(expand_source,'<hy4_own_expand_probe>','exec'),namespace)
    expanded=namespace[original.__name__]
    restores=[]
    for m in model:
        if type(m) is not MLAttention:continue
        previous=m._indexer_topk_kpool
        def select(x,params,q_resid,bsz,seqlen,*args,m=m,previous=previous,**kwargs):
            if bsz==1 and seqlen==1:
                if state.get('own_expand',False) and m.index_kpool_own and m.index_kpool==4 and m.index_topk==2048 and args[0][0]>2048:
                    return expanded(m,x,params,q_resid,bsz,seqlen,*args,**kwargs)
                if state.get('tiled_merge',False):return lowered(m,x,params,q_resid,bsz,seqlen,*args,**kwargs)
            return previous(x,params,q_resid,bsz,seqlen,*args,**kwargs)
        restores.append((m,previous));m._indexer_topk_kpool=select
    def close():
        for m,previous in restores:m._indexer_topk_kpool=previous
        cache.clear()
    return close
