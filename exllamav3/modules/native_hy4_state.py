"""Explicit HY4 cache-update and DFly correction regions.

The index update owns only the raw-key and completed-pool writes already made by
the upstream method. KV/history/rewind/selection scheduling remains upstream.
Specializations depend on query length and pool phase, never absolute position
or page-table width. Cache-layer finalizers release graphs holding its storage.
"""
import os
import threading
import weakref
import torch
from . import native_plan
from .native_regions import capture
from .native_hy4_aux import _snapshot, _absent, _cache, _blocked

updates_enabled=os.environ.get('EXL3_NATIVE_HY4_INDEX_UPDATE','1')!='0'
draft_enabled=os.environ.get('EXL3_NATIVE_HY4_DFLY','1')!='0'
_graphs=os.environ.get('EXL3_GRAPHS','1')!='0'


def _drop_layer(owner_ref, identity):
    owner=owner_ref()
    if owner is not None:
        cache=getattr(owner,'_native_regions',{})
        for key in list(cache):
            if key[0] in ('update','update_owner') and key[1]==identity:del cache[key]


def _watch_layer(layer, owner_ref):
    """Release graph storage on explicit free as well as garbage collection."""
    if not hasattr(layer,'_native_region_owners'):
        layer._native_region_owners={}
        original=weakref.WeakMethod(layer.free);layer_ref=weakref.ref(layer)
        def free():
            live=layer_ref()
            if live is not None:
                for ref in list(live._native_region_owners.values()):_drop_layer(ref,id(live))
                live._native_region_owners.clear()
            method=original()
            if method is not None:method()
        layer.free=free
    layer._native_region_owners[id(owner_ref())]=owner_ref
    weakref.finalize(layer,_drop_layer,owner_ref,id(layer))


def _children_guard(owner, names, x, extra=()):
    objects=[owner,*extra];refs=[];norms=[]
    for name in names.split():
        child=getattr(owner,name);refs.append((owner,name,True))
        if child is not None:
            objects.append(child)
            if hasattr(child,'inner'):objects.append(child.inner)
            if hasattr(child,'rms_norm_eps'):norms.append(child.key)
    if getattr(owner,'rope',None) is not None:
        objects += [owner.rope,owner.rope.rope_settings]
        refs += [(owner,'rope',True),(owner.rope,'rope_settings',True)]
    return _snapshot(objects,x,refs,norms)


def _build_update(m,layer,x,seq,bt,host,length,pos):
    from .mla_attn import MLAttention
    static=x.clone();seqlens=seq.clone();position=pos.clone()
    plane=layer.get_idx();P=m.index_kpool;D=m.index_head_dim
    batch=x.shape[0]
    table=torch.zeros((batch,plane.shape[0]),device=bt.device,dtype=bt.dtype)
    table[:,:bt.shape[1]].copy_(bt)
    completions=tuple((p%P+length)//P for p in host);state={}
    def body():
        k=m._indexer_keys(static,{},0,None,None,None)
        layer.update_idx_direct(seqlens,table,k,length)
        for b,n in enumerate(completions):
            if not n:continue
            first=seqlens.view(-1)[b]//P;epp=plane.shape[1]
            tokens=first*P+torch.arange(n*P,device=x.device)
            rows=table[b,tokens//epp].long()*epp+tokens%epp
            members=plane.view(-1,D)[rows].view(n,P,D)
            shift=position.view(-1)[b]-seqlens.view(-1)[b]
            pooled=MLAttention._kpool_proj(m,members,first,None,shift)
            layer.update_pool_direct(first.view(1).int(),table[b:b+1],pooled.unsqueeze(0))
        state['k']=k
    graph,=capture([body],x.device)
    region=native_plan.ext.NativeCapturedRegion(graph,[static,seqlens,table,position],[state['k']],[2])
    guard=_children_guard(m,'idx_wk idx_k_norm',x,[layer])
    region.retain(guard)
    return guard,region,pos


def register(m):
    from .mla_attn import MLAttention
    from ..architecture.hy_v4_flash_dfly import HyV4DFlyHead
    if type(m) is MLAttention and m.indexer_mode=='full' and m.index_kpool_mode=='proj':
        original=type(m)._indexer_update;ref=weakref.ref(m)
        def update(x,params,layer,seq,bt,host,length,position,positions,position_ids,inv_freq):
            owner=ref()
            def stock():return original(owner,x,params,layer,seq,bt,host,length,position,positions,position_ids,inv_freq)
            if (not updates_enabled or not native_plan.enabled or not _graphs or layer is None
                or x.ndim!=3 or not 1<=x.shape[0]<=3 or not 1<=length<=6 or x.shape[1]!=length
                or (x.shape[0]>1 and (length!=1 or getattr(native_plan.ext,'native_region_batched_prefix_abi',0)!=1))
                or x.dtype!=torch.half or not x.is_cuda or not x.is_contiguous()
                or seq.device!=x.device or seq.dtype!=torch.int32 or seq.numel()!=x.shape[0] or not seq.is_contiguous()
                or bt.ndim!=2 or bt.shape[0]!=x.shape[0] or bt.dtype!=torch.int32 or bt.device!=x.device or not bt.is_contiguous()
                or inv_freq is not None or position_ids is not None or len(host)!=x.shape[0]
                or owner.indexer_mode!='full' or owner.index_kpool_mode!='proj'
                or _blocked(owner,params)
                or any(params.get(k) for k in ('prefill','tp_warmup','autosplit_measure'))
                or getattr(owner.idx_wk,'lora_a_tensors',None)
                or (positions is not None and (positions.device!=x.device or positions.dtype!=torch.int32 or positions.numel()!=x.shape[0] or not positions.is_contiguous()))):return stock()
            plane=layer.get_idx();pool=layer.get_pool()
            if (plane is None or pool is None or plane.dtype!=torch.half or pool.dtype!=torch.half
                or not plane.is_contiguous() or not pool.is_contiguous() or plane.device!=x.device or pool.device!=x.device
                or any(not isinstance(p,int) or p<0 or p+length>min(bt.shape[1],plane.shape[0])*plane.shape[1] for p in host)):return stock()
            with torch.cuda.device(x.device):
                if torch.cuda.is_current_stream_capturing():return stock()
            # Generator staging pads the table to 16 columns. A final padded
            # group may exceed the physical page count; only the live prefix
            # can be consumed, as bounded above. Keep the captured capacity fixed.
            if bt.shape[1]>plane.shape[0]:bt=bt[:,:plane.shape[0]].contiguous()
            cache=_cache(owner);identity=id(layer)
            marker=('update_owner',identity)
            if marker not in cache:
                cache[marker]=weakref.ref(layer)
                _watch_layer(layer,ref)
            completions=tuple((p%owner.index_kpool+length)//owner.index_kpool for p in host)
            key=('update',identity,length,completions,x.device,threading.get_ident())
            entry=cache.get(key)
            if entry is not None and not entry[0].check(x,params):del cache[key];entry=None
            if entry is None:
                # Mirror the upstream norm-export contract before capture.
                if owner.idx_k_norm.key in params.get('export_state_norm_keys',()):return stock()
                pos=torch.empty((x.shape[0],),device=x.device,dtype=torch.int32)
                if positions is None:pos.fill_(position)
                else:pos.copy_(positions.view(-1))
                entry=_build_update(owner,layer,x,seq,bt,host,length,pos);cache[key]=entry
            if positions is None:
                entry[2].fill_(position);pos=entry[2]
            else:pos=positions.view(-1)
            return entry[1].run([x,seq,bt,pos])[0]
        m._indexer_update=update
    elif type(m) is HyV4DFlyHead:
        original=type(m).correct;ref=weakref.ref(m)
        names='hidden_norm embed_norm gate_proj up_proj down_proj'
        def correct(h,e,params):
            owner=ref()
            def stock():return original(owner,h,e,params)
            if (not draft_enabled or not native_plan.enabled or not _graphs or h.ndim!=3
                or not 1<=h.shape[0]<=3 or h.shape[1]!=1 or h.shape!=e.shape
                or h.dtype!=torch.half or e.dtype!=torch.half or not h.is_cuda or h.device!=e.device
                or not h.is_contiguous() or not e.is_contiguous() or any(k in params for k in _absent)
                or any(getattr(getattr(owner,k),'lora_a_tensors',None) for k in names.split())
                or any(getattr(owner,k).key in params.get('export_state_norm_keys',()) for k in ('hidden_norm','embed_norm'))):return stock()
            cache=_cache(owner);key=('correct',h.device,tuple(h.shape),threading.get_ident())
            entry=cache.get(key)
            if entry is not None and not entry[0].check(h,params):del cache[key];entry=None
            if entry is None:
                hidden=h.clone();embedding=e.clone();state={}
                def body():state['out']=original(owner,hidden,embedding,{})
                graph,=capture([body],h.device)
                region=native_plan.ext.NativeCapturedRegion(graph,[hidden,embedding],[state['out']])
                entry=(_children_guard(owner,names,h),region);cache[key]=entry
                region.retain(entry[0])
            return entry[1].run([h,e])[0]
        m.correct=correct
