"""Installed-wheel TabbyAPI validation; authenticated diagnostics, no persistent edits."""
import hashlib
import importlib.metadata as md
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'util'))
from v166_test_progress import pytest_configure
pytest_configure(None)
sys.path.insert(0,'D:/tabbyAPI')
import torch
import exllamav3
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import native_plan
from exllamav3.generator.generator import Generator
from hy4_native_validation import native_snapshot,region_snapshot
from common import model as serving
from common.auth import check_admin_key
from endpoints import server
from fastapi import Depends,HTTPException
from loguru import logger
import uvicorn

assert Path(exllamav3.__file__).is_relative_to(Path('D:/tabbyAPI/venv'))
assert Path(ext.__file__).is_relative_to(Path('D:/tabbyAPI/venv'))
assert os.environ['CUDA_VISIBLE_DEVICES']=='2,1,0'
assert os.environ['EXL3_NGRAM_STREAM']=='1'
assert ext.native_region_abi==1
state=dict(name='startup',jobs=[],schedule=[],barrier_expected=0)

def redact(record):
    if 'Your API key is:' in record['message']:
        record['message']='Existing authentication credentials loaded (redacted).'
logger.configure(patcher=redact)

def status():
    c=serving.container
    loaded=bool(c and c.loaded)
    g=c.generator.generator if loaded and c.generator else None
    grams=[dict(key=m.key,mode=m.mode,stats=m.prefetch_stats) for m in c.model
           if type(m).__name__=='NGramEmbedding'] if loaded and not c.model.loaded_tp else []
    return dict(version=md.version('exllamav3'),package=exllamav3.__file__,extension=ext.__file__,
        extension_sha256=hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest(),
        model_loaded=loaded,ir=native_plan.enabled,visible=os.environ['CUDA_VISIBLE_DEVICES'],ngrams=grams,
        native=native_snapshot(c.model) if loaded else {},regions=region_snapshot(c.model,c.draft_model) if loaded else [],
        generator=dict(batch=g.max_batch_size,drafts=g.num_draft_tokens,dynamic=g.dynamic_draft,
                       cache_tokens=g.cache.max_num_tokens) if g else None,
        memory=[dict(device=i,allocated=torch.cuda.memory_allocated(i),reserved=torch.cuda.memory_reserved(i),
                     peak=torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())])

original_iterate=Generator.iterate
def iterate(self,*args,**kwargs):
    # Validation-only enrollment barrier: hold the first step until the HTTP
    # clients have queued the declared cohort. No model/decoder work changes.
    if state['barrier_expected']:
        if len(self.pending_jobs)<state['barrier_expected']:
            assert time.monotonic()<state['barrier_deadline'],'HTTP enrollment timeout'
            return []
        state['barrier_expected']=0
    state['schedule'].append(dict(active=[(j.serial_number,j.new_tokens,j.is_prefill_done()) for j in self.active_jobs],
                                  pending=[j.serial_number for j in self.pending_jobs]))
    results=original_iterate(self,*args,**kwargs)
    for result in results:
        if result.get('eos'):
            j=result['job']
            row={k:result.get(k) for k in ('prompt_tokens','cached_tokens','new_tokens','time_prefill','time_generate','eos_reason')}
            row.update(serial=j.serial_number,ids=j.sequences[0].sequence_ids.torch().tolist(),accepted=j.accepted_draft_tokens,
                       rejected=j.rejected_draft_tokens,draft_stats=j.draft_stats)
            state['jobs'].append(row)
    return results
Generator.iterate=iterate

original_setup=server.setup_app
def setup(*args,**kwargs):
    app=original_setup(*args,**kwargs)
    @app.get('/__validation/status',dependencies=[Depends(check_admin_key)])
    async def get_status():return status()
    @app.post('/__validation/control',dependencies=[Depends(check_admin_key)])
    async def control(body:dict):
        c=serving.container
        if not c or not c.loaded:raise HTTPException(409,'no model')
        if c.active_job_ids or c.generator.jobs:raise HTTPException(409,'requests active')
        saved=(c.draft_model,c.draft_cache,c.draft_num_tokens)
        if not body.get('draft'):
            c.draft_model=c.draft_cache=None;c.draft_num_tokens=0
        try:await c.create_generator()
        finally:c.draft_model,c.draft_cache,c.draft_num_tokens=saved
        g=c.generator.generator
        assert (g.draft_model is not None)==bool(body.get('draft'))
        g.num_draft_tokens=5 if body.get('draft') else 0
        g.record_draft_stats=True
        native_plan.enabled=bool(body.get('native'))
        state.update(name=body.get('name','run'),jobs=[],schedule=[],
                     barrier_expected=int(body.get('barrier_expected',0)),barrier_deadline=time.monotonic()+30)
        return status()
    @app.get('/__validation/queue',dependencies=[Depends(check_admin_key)])
    async def queue():return dict(enqueued=len(serving.container.generator.jobs))
    @app.get('/__validation/results',dependencies=[Depends(check_admin_key)])
    async def results():return dict(state=state,status=status())
    @app.post('/__validation/shutdown',dependencies=[Depends(check_admin_key)])
    async def shutdown():
        instance.should_exit=True
        return dict(shutdown=True)
    return app
server.setup_app=setup
original_init=uvicorn.Server.__init__
def init(self,*args,**kwargs):
    global instance
    instance=self;original_init(self,*args,**kwargs)
uvicorn.Server.__init__=init

if __name__=='__main__':
    import main
    main.entrypoint()
