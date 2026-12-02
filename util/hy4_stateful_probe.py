"""Disposable index-update and DFly-correction capture feasibility experiments."""
import torch


class IndexUpdateRegion:
    def __init__(self,m,layer,x,seq,bt,host,seqlen,position,positions):
        self.m=m;self.layer=layer;self.x=x.clone();self.seq=seq.clone();self.bt=bt.clone()
        self.position=torch.zeros((),dtype=torch.int32,device=x.device)
        self.position.fill_(position if positions is None else host[0])
        self.pos=positions.clone() if positions is not None else None
        self.length=seqlen;self.n=(host[0]%m.index_kpool+seqlen)//m.index_kpool
        stream=torch.cuda.Stream(device=x.device);stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            self.body();self.body();self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):self.body()
        torch.cuda.current_stream(x.device).wait_stream(stream)
        self.checked=False
    def body(self):
        from exllamav3.modules.mla_attn import MLAttention
        m=self.m;P=m.index_kpool;D=m.index_head_dim
        self.k=m._indexer_keys(self.x,{},0,None,None,None)
        self.layer.update_idx_direct(self.seq,self.bt,self.k,self.length)
        if self.n:
            first=self.seq.view(-1)[0]//P
            plane=self.layer.get_idx();epp=plane.shape[1]
            tok=first*P+torch.arange(self.n*P,device=self.x.device)
            raw=self.bt[0,tok//epp].long()*epp+tok%epp
            members=plane.view(-1,D)[raw].view(self.n,P,D)
            shift=(self.position if self.pos is None else self.pos.view(-1)[0].int())-self.seq.view(-1)[0].int()
            pooled=MLAttention._kpool_proj(m,members,first,None,shift)
            self.layer.update_pool_direct(first.view(1).int(),self.bt,pooled.unsqueeze(0))
    def run(self,x,params,seq,bt,host,seqlen,position,positions,position_ids,inv_freq,original):
        self.x.copy_(x);self.seq.copy_(seq);self.bt.copy_(bt);self.position.fill_(position)
        if self.pos is not None:self.pos.copy_(positions)
        self.graph.replay()
        if not self.checked:
            actual=self.k.clone();raw=self.layer.get_idx().clone();pool=self.layer.get_pool().clone()
            expected=original(x,params,self.layer,seq,bt,host,seqlen,position,positions,position_ids,inv_freq)
            assert torch.equal(actual,expected),'index keys'
            assert torch.equal(raw,self.layer.get_idx()),'raw index plane'
            assert torch.equal(pool,self.layer.get_pool()),'pooled index plane'
            self.checked=True
        return self.k


class CorrectionRegion:
    def __init__(self,original,h,e):
        self.h=h.contiguous().clone();self.e=e.contiguous().clone();self.original=original
        stream=torch.cuda.Stream(device=h.device);stream.wait_stream(torch.cuda.current_stream(h.device))
        with torch.cuda.stream(stream):
            self.body();self.body();self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):self.body()
        torch.cuda.current_stream(h.device).wait_stream(stream);self.checked=False
    def body(self):self.out=self.original(self.h,self.e,{})
    def run(self,h,e,params):
        self.h.copy_(h);self.e.copy_(e);self.graph.replay()
        if not self.checked:
            assert torch.equal(self.out,self.original(h,e,params)),'DFly correction'
            self.checked=True
        return self.out


def install(model,draft,state,restores):
    from exllamav3.modules.mla_attn import MLAttention
    regions={};corrections={}
    for m in model:
        if type(m) is not MLAttention or m.indexer_mode!='full' or m.index_kpool_mode!='proj':continue
        original=m._indexer_update
        def update(x,params,layer,seq,bt,host,seqlen,position,positions,position_ids,inv_freq,m=m,original=original):
            if (not state.get('index_update') or x.shape[0]!=1 or not 1<=seqlen<=6 or layer is None
                or inv_freq is not None or position_ids is not None or not x.is_contiguous()
                or seq.device!=x.device or params.get('prefill')):
                return original(x,params,layer,seq,bt,host,seqlen,position,positions,position_ids,inv_freq)
            key=(m.key,id(layer),seqlen,host[0]%m.index_kpool,tuple(bt.shape),positions is not None)
            if key not in regions:regions[key]=IndexUpdateRegion(m,layer,x,seq,bt,host,seqlen,position,positions)
            state['index_update_calls']=state.get('index_update_calls',0)+1
            return regions[key].run(x,params,seq,bt,host,seqlen,position,positions,position_ids,inv_freq,original)
        restores.append((m,'_indexer_update',original));m._indexer_update=update
    if draft is not None:
        original=draft.head.correct
        def correct(h,e,params):
            if not state.get('draft_correct'):return original(h,e,params)
            key=(tuple(h.shape),tuple(e.shape),h.device)
            if key not in corrections:corrections[key]=CorrectionRegion(original,h,e)
            state['draft_correct_calls']=state.get('draft_correct_calls',0)+1
            return corrections[key].run(h,e,params)
        restores.append((draft.head,'correct',original));draft.head.correct=correct
