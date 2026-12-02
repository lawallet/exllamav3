"""Disposable identity-HC graph feasibility probe, never imported by production.

Three stages around unchanged stock attention/MLP. Copies every changing input;
no fixed-pointer assumption about the caller. B1--3/Q1--6 decode only.
"""
import torch

class Stages:
    def __init__(self,block,x):
        self.block=block
        self.x=x.clone()
        self.attn_y=torch.zeros(x.shape[:2]+(x.shape[-1],),device=x.device,dtype=torch.float32)
        self.mlp_y=torch.zeros_like(self.attn_y)
        self.post0=self.post1=self.y0=self.y1=None
        self.graphs=[]
        self.oracle_checked=False
        stream=torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            for fn in (self.begin_body,self.middle_body,self.finish_body):
                fn();fn()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):fn()
                self.graphs.append(g)
        torch.cuda.current_stream(x.device).wait_stream(stream)

    def begin_body(self):
        b=self.block
        p,_,y,_=b.attn_hc.mix_norm(self.x,{},b.attn_norm)
        self.post0=p.clone()
        self.y0=b.attn_norm.forward(y,{},out_dtype=torch.half)

    def middle_body(self):
        b=self.block
        y=b.attn_post_norm.forward(self.attn_y,{},out_dtype=torch.float)
        b.attn_hc.apply_(self.x,y,self.post0,None,{})
        p,_,y,_=b.mlp_hc.mix_norm(self.x,{},b.mlp_norm)
        self.post1=p.clone()
        self.y1=b.mlp_norm.forward(y,{},out_dtype=torch.half)

    def finish_body(self):
        b=self.block
        y=b.mlp_post_norm.forward(self.mlp_y,{},out_dtype=torch.float)
        b.mlp_hc.apply_(self.x,y,self.post1,None,{})

    def forward(self,x,params):
        self.x.copy_(x);self.graphs[0].replay()
        b=self.block
        if not self.oracle_checked:
            reference=x.clone()
            post0,_,y,_=b.attn_hc.mix_norm(reference,{},b.attn_norm)
            post0=post0.clone()
            y=b.attn_norm.forward(y,{},out_dtype=torch.half)
            assert torch.equal(y,self.y0) and torch.equal(post0,self.post0), (b.key,'begin')
        self.attn_y.copy_(self.block.attn.forward(self.y0,params));self.graphs[1].replay()
        if not self.oracle_checked:
            y=b.attn_post_norm.forward(self.attn_y,{},out_dtype=torch.float)
            b.attn_hc.apply_(reference,y,post0,None,{})
            post1,_,y,_=b.mlp_hc.mix_norm(reference,{},b.mlp_norm)
            post1=post1.clone()
            y=b.mlp_norm.forward(y,{},out_dtype=torch.half)
            assert torch.equal(reference,self.x) and torch.equal(y,self.y1) and torch.equal(post1,self.post1), (b.key,'middle')
        self.mlp_y.copy_(self.block.mlp.forward(self.y1,params));self.graphs[2].replay()
        if not self.oracle_checked:
            y=b.mlp_post_norm.forward(self.mlp_y,{},out_dtype=torch.float)
            b.mlp_hc.apply_(reference,y,post1,None,{})
            assert torch.equal(reference,self.x), (b.key,'finish')
            self.oracle_checked=True
        x.copy_(self.x)
        return x

def install(model):
    from types import MethodType
    restores=[]; counters=dict(executions=0,builds=0,fallbacks=0,enabled=False); cache={}
    for block in model.modules:
        if getattr(block,'attn_hc',None) is None:continue
        assert not block.attn_hc.comb and not block.mlp_hc.comb
        original=block.forward
        def forward(self,x,params,out_dtype=None,original=original):
            if (not counters['enabled'] or not 1<=x.shape[0]<=3 or not 1<=x.shape[1]<=6 or params.get('prefill') or params.get('export_states') is not None
                or out_dtype is not None or self.attn.device!=self.device):
                counters['fallbacks']+=1
                return original(x,params,out_dtype)
            key=(self.key,tuple(x.shape[:2]))
            if key not in cache:
                cache[key]=Stages(self,x);counters['builds']+=1
            counters['executions']+=1
            result=cache[key].forward(x,params)
            counters['checked_specializations']=sum(s.oracle_checked for s in cache.values())
            return result
        block.forward=MethodType(forward,block)
        restores.append((block,original))
    def restore():
        for block,original in restores:block.forward=original
    return restore,counters
