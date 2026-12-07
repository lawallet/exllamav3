"""HY4 stateless pooling and Engram GPU regions, registered by common IR hooks."""
import os
import threading
import weakref
import torch
from . import native_plan
from .native_regions import capture

enabled = os.environ.get('EXL3_NATIVE_HY4_AUX', '1') != '0'
_graphs = os.environ.get('EXL3_GRAPHS', '1') != '0'
_absent = ['capture','quant_preserve','backend','loras','ovr','reconstruct',
           'capture_sens','capture_qmaps','capture_only','moe_affinity','activate_all_experts']


def _blocked(owner, params):
    backend=getattr(owner,'_native_hy4_tp_backend',None)
    return (any(k in params for k in _absent if k!='backend')
            or ('backend' in params and (backend is None or params['backend'] is not backend)))


def _snapshot(objects, x, references=(), norm_keys=(), *, bind_backend=True):
    attributes = list(references); tensors=[]
    # Snapshot only scalar/tensor execution state, never lazy caches, model
    # trees or history. Empty LoRA maps are checked for in-place insertion.
    for obj in objects:
        for name,value in vars(obj).items():
            if isinstance(value,(int,float,str,bool,type(None),torch.dtype,torch.device,torch.Tensor)) or name in ('bc','inner'):
                attributes.append((obj,name,isinstance(value,torch.Tensor) or name in ('bc','inner')))
                if isinstance(value,torch.Tensor):tensors.append(value)
        if hasattr(obj,'lora_a_tensors'):attributes.append((obj,'lora_a_tensors',False))
    backend=getattr(objects[0],'_native_hy4_tp_backend',None) if bind_backend else None
    absent=[k for k in _absent if k!='backend'] if backend is not None else _absent
    guard=native_plan.ext.NativeModuleGuard(attributes,tensors,x,absent,
        ['prefill','tp_warmup','autosplit_measure'],list(norm_keys))
    if backend is not None and getattr(native_plan.ext,'native_guard_parameter_abi',0)==1:
        guard.require_parameter('backend',backend)
    return guard


def _cache(m):
    if not hasattr(m,'_native_regions'):m._native_regions={}
    return m._native_regions


def _on():
    return enabled and _graphs and native_plan.enabled


def register(m):
    from .mla_attn import MLAttention
    from .ple import PLELayer
    if type(m) is MLAttention and m.indexer_mode=='full' and m.index_kpool_mode=='proj':
        original=type(m)._kpool_proj; ref=weakref.ref(m)
        def pool(members,first_pool,inv_freq=None,shift=None):
            owner=ref()
            if (not _on() or inv_freq is not None or not isinstance(first_pool,int)
                or members.ndim!=3 or not 1<=members.shape[0]<=2
                or not members.is_cuda or not members.is_contiguous()
                or members.shape[1:]!=(owner.index_kpool,owner.index_head_dim)
                or owner.index_kpool_mode!='proj'):
                return original(owner,members,first_pool,inv_freq,shift)
            key=('pool',members.device,tuple(members.shape),members.dtype,threading.get_ident(),
                 None if shift is None else (tuple(shift.shape),shift.dtype,shift.device))
            cache=_cache(owner); entry=cache.get(key)
            if entry is not None and not entry[0].check(members,{}):
                del cache[key];entry=None
            if entry is None:
                static=members.clone();first=torch.zeros((),device=members.device,dtype=torch.long)
                s=shift.clone() if shift is not None else None
                state={}
                def body():state['out']=original(owner,static,first,None,s)
                graph,=capture([body],members.device)
                region=native_plan.ext.NativeCapturedRegion(graph,[static]+([s] if s is not None else []),[state['out']])
                objects=[owner];refs=[]
                if owner.rope is not None:
                    objects += [owner.rope,owner.rope.rope_settings]
                    refs += [(owner,'rope',True),(owner.rope,'rope_settings',True)]
                entry=(_snapshot(objects,members,refs,bind_backend=False),region,first)
                region.retain(entry[0])
                cache[key]=entry
            entry[2].fill_(first_pool)
            return entry[1].run([members]+([shift] if shift is not None else []))[0]
        m._kpool_proj=pool
    elif type(m) is PLELayer:
        original=type(m).forward_streams_reference; ref=weakref.ref(m)
        def engram(x,emb,params,conv_state=None):
            owner=ref()
            def stock():return original(owner,x,emb,params,conv_state)
            if (not _on() or conv_state is not None or not owner.stateless or owner.conv_kernel_size
                or x.ndim!=4 or not 1<=x.shape[0]<=3 or not 1<=x.shape[1]<=6
                or x.dtype!=torch.float32 or not x.is_cuda or not x.is_contiguous()
                or not emb.is_contiguous() or emb.device!=x.device
                or _blocked(owner,params)
                or any(params.get(k) for k in ('prefill','tp_warmup','autosplit_measure'))):return stock()
            children=[getattr(owner,k) for k in ('kv_proj','key_proj','value_proj','value_norm','norm_key','norm_query')]
            norms=[n.key for n in (owner.value_norm,owner.norm_key,owner.norm_query) if n is not None]
            if any(k in params.get('export_state_norm_keys',()) for k in norms):return stock()
            if any(getattr(c,'lora_a_tensors',None) for c in children if c is not None):return stock()
            key=('engram',x.device,tuple(x.shape),tuple(emb.shape),emb.dtype,threading.get_ident())
            cache=_cache(owner);entry=cache.get(key)
            if entry is not None and not entry[0].check(x,params):del cache[key];entry=None
            if entry is None:
                static=x.clone();e=emb.clone();state={}
                def body():state['out'],_=original(owner,static,e,{})
                graph,=capture([body],x.device)
                region=native_plan.ext.NativeCapturedRegion(graph,[static,e],[state['out']])
                refs=[(owner,k,True) for k in ('kv_proj','key_proj','value_proj','value_norm','norm_key','norm_query')]
                objects=[owner]
                for child in children:
                    if child is not None:
                        objects.append(child)
                        if hasattr(child,'inner'):objects.append(child.inner)
                entry=(_snapshot(objects,x,refs,norms),region)
                region.retain(entry[0])
                cache[key]=entry
            return entry[1].run([x,emb])[0],None
        m.forward_streams_reference=engram
