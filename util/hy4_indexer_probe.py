"""Disposable unchanged scoring/top-k with one existing pool-expansion kernel."""
import torch


def install(model, state, restores):
    from exllamav3.modules.mla_attn import MLAttention, _score_tile
    from exllamav3.modules.attention_fn.dsa_triton import dsa_indexer_scores, _dsa_pool_expand_kernel
    from exllamav3.util.tensor import g_tensor_cache
    from exllamav3.ext import exllamav3_ext as ext
    checked=set()
    for m in model:
        if type(m) is not MLAttention or not m.index_kpool:continue
        original=m._indexer_topk_kpool
        def selection(x,params,q_resid,bsz,seqlen,host_seqlens,
                      k_idx_chunk=None,idx_pool=None,pool_plane=None,block_table=None,
                      position=0,positions=None,position_ids=None,inv_freq=None,m=m,original=original):
            def stock():return original(x,params,q_resid,bsz,seqlen,host_seqlens,
                k_idx_chunk,idx_pool,pool_plane,block_table,position,positions,position_ids,inv_freq)
            P=m.index_kpool;total=max(host_seqlens)+seqlen;count=total//P
            if (not state.get('indexer') or bsz!=1 or not 1<=seqlen<=4 or pool_plane is None
                or m.index_kpool_own or count<=0 or count>_score_tile):return stock()
            H,D=m.index_n_heads,m.index_head_dim
            q=m.idx_wq_b.forward(q_resid,params).view(bsz,seqlen,H,D).contiguous()
            w=m.idx_weights.forward(x,params)
            k=min(m.index_topk//P,count);kp=(k+31)//32*32
            pad=(max(k*P+(P-1 if m.index_kpool_tail else 0),1)+31)//32*32
            epp=pool_plane.shape[1];stride=max(epp,_score_tile//epp*epp)
            backing=g_tensor_cache.get(x.device,(256*stride,),torch.half,'dsa_stile')
            scores=dsa_indexer_scores(q[0],w[0],pool_plane.view(-1,D),host_seqlens[0],P,count,
                scores=backing[:seqlen*stride].view(seqlen,stride),block_table=block_table[0],epp=epp)
            selected=torch.empty((seqlen,kp),device=x.device,dtype=torch.int32)
            out=torch.empty((seqlen,pad),device=x.device,dtype=torch.int32)
            ext.dsa_topk(scores,selected,k,None,0)
            _dsa_pool_expand_kernel[(seqlen,(pad+255)//256)](selected,out,host_seqlens[0],
                P=P,SEL=k,K_pad=pad,KP_pool=kp,TAIL=int(m.index_kpool_tail),SEQ=seqlen,MULTIROW=0,
                BLOCK=256,num_warps=4,num_stages=1)
            state['indexer_calls']=state.get('indexer_calls',0)+1
            key=(m.key,seqlen)
            if key not in checked:
                expected=stock();assert torch.equal(out,expected),(key,'indexer expansion')
                checked.add(key)
            return out
        restores.append((m,'_indexer_topk_kpool',original));m._indexer_topk_kpool=selection
