"""Actual-weight stage, logits and KV/indexer oracles for the HY4 campaign."""
import hashlib
import torch

def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()

def cache_tensors(cache):
    for key, layer in cache.layers.items():
        for name in ('k', 'v', 'k_idx', 'k_pool'):
            t=getattr(layer,name,None)
            if t is not None:yield f'{key}:{name}',t

def clear_cache(cache):
    for _,t in cache_tensors(cache):t.zero_()

def cache_hashes(cache):
    return {key:digest(t) for key,t in cache_tensors(cache)}

def native_snapshot(model):
    return {b.key:[dict(shape=p.shape,captures=p.graph_captures,replays=p.graph_replays)
            for entry in getattr(b,'_native_hy4',{}).values() for p in [entry[1]]]
            for b in model.modules if getattr(b,'_native_hy4',{})}


def region_snapshot(model,draft=None):
    result=[]
    for owner,role in ((model,'target'),(draft,'draft')):
        if owner is None:continue
        for module in owner:
            for key,entry in getattr(module,'_native_regions',{}).items():
                if isinstance(entry,tuple) and len(entry)>1 and hasattr(entry[1],'replays'):
                    result.append(dict(role=role,module=module.key,specialization=str(key),replays=entry[1].replays))
    return result

def audit(model):
    records=dict(stages={},logits=[]);restores=[]
    def check(label,actual,expected):
        assert torch.equal(actual,expected),label
        records['stages'][label]=records['stages'].get(label,0)+1
    class Shadow:
        def __init__(self,plan,block):self.plan,self.block=plan,block
        @property
        def complete_mlp(self):return getattr(self.plan,'complete_mlp',False)
        def complete(self,x,y):
            b=self.block
            boundary=y
            y=b.attn_post_norm.forward(y,{},out_dtype=torch.float)
            b.attn_hc.apply_(self.ref,y,self.post,None,{})
            post,_,y,_=b.mlp_hc.mix_norm(self.ref,{},b.mlp_norm);post=post.clone()
            y=b.mlp_norm.forward(y,{},out_dtype=torch.half)
            y=b.mlp.forward(y,{})
            y=b.mlp_post_norm.forward(y,{},out_dtype=torch.float)
            b.mlp_hc.apply_(self.ref,y,post,None,{})
            self.plan.complete(x,boundary)
            check(b.key+':complete',x,self.ref)
        def begin(self,x):
            self.ref=x.clone();b=self.block
            post,_,y,_=b.attn_hc.mix_norm(self.ref,{},b.attn_norm)
            self.post=post.clone();expected=b.attn_norm.forward(y,{},out_dtype=torch.half)
            out=self.plan.begin(x);check(b.key+':begin',out,expected)
            return out
        def middle(self,x,y):
            b=self.block
            boundary=y
            y=b.attn_post_norm.forward(y,{},out_dtype=torch.float)
            b.attn_hc.apply_(self.ref,y,self.post,None,{})
            post,_,y,_=b.mlp_hc.mix_norm(self.ref,{},b.mlp_norm)
            self.post=post.clone();expected=b.mlp_norm.forward(y,{},out_dtype=torch.half)
            # The original boundary is needed, not the reference's mixed input.
            out=self.plan.middle(x,boundary)
            check(b.key+':middle',out,expected);check(b.key+':residual-middle',x,self.ref)
            return out
        def finish(self,x,y):
            b=self.block
            expected=b.mlp_post_norm.forward(y,{},out_dtype=torch.float)
            b.mlp_hc.apply_(self.ref,expected,self.post,None,{})
            self.plan.finish(x,y);check(b.key+':finish',x,self.ref)
    for block in model.modules:
        original=getattr(block,'_native_plan_get',None)
        if original is None:continue
        def get(block,x,params,original=original):
            p=original(block,x,params)
            return Shadow(p,block) if p is not None else None
        restores.append((block,'_native_plan_get',original));block._native_plan_get=get
    original=model.forward
    def forward(*args,**kwargs):
        out=original(*args,**kwargs)
        records['logits'].append(dict(shape=list(out.shape),sha256=digest(out)))
        return out
    restores.append((model,'forward',original));model.forward=forward
    def restore():
        for obj,key,value in reversed(restores):setattr(obj,key,value)
    return records,restore
