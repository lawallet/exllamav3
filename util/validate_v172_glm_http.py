"""Verify the selected GLM TP2 deployment policy through the installed TabbyAPI wheel."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import httpx
import yaml

ROOT=Path(__file__).resolve().parents[1]
TABBY=Path('D:/tabbyAPI')
MODEL='GLM-5.3-Flash-Uncensored-EXL3-3.05bpw'
VERSION='1.7.2+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.2'
PROMPTS=[
    'Implement a bounded LRU cache in Python with get and put methods. Explain eviction and provide tests.',
    'Write a story about a cartographer discovering a city that appears only at low tide. Develop the setting and characters.',
    'Implement topological sorting in Python, with cycle detection and tests for disconnected vertices.',
]
def save(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

async def cohorts(out,key,diagnose=False,synchronize=False):
    async with httpx.AsyncClient(base_url='http://127.0.0.1:5008',headers={'Authorization':'Bearer '+key},timeout=1800,trust_env=False) as c:
        async def post(path,body):
            r=await c.post(path,json=body);r.raise_for_status();return r.json()
        async def request(text,tokens):
            start=time.perf_counter()
            result=await post('/v1/chat/completions',dict(model=MODEL,messages=[dict(role='user',content=text)],stream=False,
                stream_options=dict(include_usage=True),
                max_tokens=tokens,min_tokens=tokens,temperature=0,top_k=1,top_p=1,min_p=0,
                repetition_penalty=1,frequency_penalty=0,presence_penalty=0,token_healing=False))
            assert result['usage']['completion_tokens']==tokens,result['usage']
            return dict(wall=time.perf_counter()-start,response=result)
        pairs=[]
        # Small installed-wheel check after engine correctness/performance controls.
        cases=[('warm',1,False,64,False),('ordinary',1,False,512,False),
               ('mtp-warm',1,True,128,False),('mtp',1,True,512,False),
               ('long',1,False,128,True)]
        if diagnose:cases=[('batch3',3,False,256,False)]
        for label,batch,draft,tokens,long in cases:
            texts=PROMPTS[:batch]
            if long:texts=['\n'.join(f'Record {i}: river station {i%31}, level {i%97}.' for i in range(650))+'\n'+texts[0]]
            paired=[]
            for run_index,native in enumerate((False,False,True,True) if diagnose else (False,True)):
                name=label+('-native' if native else '-stock')
                if diagnose:name+='-r'+str(run_index)
                control=await post('/__validation/control',dict(name=name,native=native,draft=draft,
                    barrier_expected=batch if synchronize and batch>1 else 0))
                assert control['generator']['drafts']==(3 if draft else 0)
                if synchronize and batch>1:
                    tasks=[]
                    for text in texts:
                        tasks.append(asyncio.create_task(request(text,tokens)))
                        deadline=time.monotonic()+30
                        while True:
                            response=await c.get('/__validation/queue');response.raise_for_status()
                            if response.json()['enqueued']>=len(tasks):break
                            assert time.monotonic()<deadline,'HTTP enqueue timeout'
                            await asyncio.sleep(.01)
                    requests=await asyncio.gather(*tasks)
                else:requests=await asyncio.gather(*(request(t,tokens) for t in texts))
                r=await c.get('/__validation/results');r.raise_for_status();diagnostics=r.json()
                assert len(diagnostics['state']['jobs'])==batch
                if 'tp' in diagnostics['status']:
                    assert all(len(rank['blocks'])==45 for rank in diagnostics['status']['tp'])
                    def executions(status):
                        return {(rank['rank'],block['key']):block['executions']
                                for rank in status['tp'] for block in rank['blocks']}
                    before,after=executions(control),executions(diagnostics['status'])
                    assert before.keys()==after.keys() and after,name+' missing TP diagnostics'
                    assert all((after[key]>before[key])==native for key in after),name+' native execution mismatch'
                row=dict(name=name,control=control,requests=requests,diagnostics=diagnostics)
                save(out/(name+'.json'),row);paired.append(row)
                print('HTTP',name,'tokens',sum(q['response']['usage']['completion_tokens'] for q in requests),flush=True)
            def jobs(row):return sorted(row['diagnostics']['state']['jobs'],key=lambda j:j['ids'][0])
            if diagnose:
                matrix=[]
                for i,a in enumerate(paired):
                    for b in paired[i+1:]:
                        matrix.append(dict(left=a['name'],right=b['name'],
                            tokens_exact=[j['ids'] for j in jobs(a)]==[j['ids'] for j in jobs(b)],
                            schedules_exact=a['diagnostics']['state']['schedule']==b['diagnostics']['state']['schedule']))
                save(out/'diagnostic-comparisons.json',matrix)
                return dict(diagnostic=True,comparisons=matrix,final_status=paired[-1]['diagnostics']['status'])
            stock,native=map(jobs,paired)
            if synchronize and batch>1:
                assert paired[0]['diagnostics']['state']['schedule']==paired[1]['diagnostics']['state']['schedule'],label+' schedule mismatch'
                assert [(j['serial'],j['ids'][0][:j['prompt_tokens']]) for j in stock]==[(j['serial'],j['ids'][0][:j['prompt_tokens']]) for j in native],label+' slot mismatch'
            assert [j['ids'] for j in stock]==[j['ids'] for j in native],label+' token mismatch'
            acceptance=all((a['accepted'],a['rejected'],a['draft_stats'])==(b['accepted'],b['rejected'],b['draft_stats']) for a,b in zip(stock,native))
            # Concurrent HTTP arrival can change verification batch membership; record this separately.
            if batch==1:assert acceptance,label+' acceptance mismatch'
            pairs.append(dict(case=label,batch=batch,draft=draft,tokens_exact=True,acceptance_exact=acceptance))
        streamed=[]
        for native in (False,True):
            name='stream-native' if native else 'stream-stock'
            control=await post('/__validation/control',dict(name=name,native=native,draft=False))
            chunks=[];done=False;start=time.perf_counter()
            async with c.stream('POST','/v1/chat/completions',json=dict(model=MODEL,
                    messages=[dict(role='user',content=PROMPTS[1])],stream=True,stream_options=dict(include_usage=True),
                    max_tokens=128,min_tokens=128,temperature=0,top_k=1,top_p=1,min_p=0,
                    repetition_penalty=1,frequency_penalty=0,presence_penalty=0,token_healing=False)) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith('data: '):continue
                    payload=line[6:]
                    if payload=='[DONE]':done=True;continue
                    chunks.append(json.loads(payload))
            assert done and chunks,name+' incomplete SSE response'
            r=await c.get('/__validation/results');r.raise_for_status();diagnostics=r.json()
            assert len(diagnostics['state']['jobs'])==1
            before,after=executions(control),executions(diagnostics['status'])
            assert before.keys()==after.keys() and all((after[k]>before[k])==native for k in after)
            row=dict(name=name,control=control,chunks=chunks,wall=time.perf_counter()-start,diagnostics=diagnostics)
            save(out/(name+'.json'),row);streamed.append(row)
            print('HTTP',name,'SSE complete',flush=True)
        def content(row):
            return ''.join(choice.get('delta',{}).get('content','') or ''
                           for chunk in row['chunks'] for choice in chunk.get('choices',[]))
        assert content(streamed[0])==content(streamed[1]) and content(streamed[1])
        assert streamed[0]['diagnostics']['state']['jobs'][0]['ids']==streamed[1]['diagnostics']['state']['jobs'][0]['ids']
        pairs.append(dict(case='stream',batch=1,draft=False,tokens_exact=True,content_exact=True))
        final=streamed[-1]['diagnostics']['status']
        assert final['native'] and len(final['tp'])==2
        assert all(len(rank['blocks'])==45 and all(b['graph_replays']>0 for b in rank['blocks'])
                   for rank in final['tp'])
        save(out/'parity.json',pairs)
        return dict(pairs=pairs,final_status=final)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--diagnose-batch3',action='store_true')
    p.add_argument('--synchronize-concurrent-start',action='store_true')
    p.add_argument('--tp-ranks',type=int,choices=(2,),default=2)
    p.add_argument('--shared-stream',choices=('auto','main'),required=True)
    p.add_argument('--cache-from',type=Path,help='Reuse compiler artifacts from a same-wheel server that shut down cleanly')
    p.add_argument('--version',default=VERSION)
    a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    stage=out/'harness';(stage/'util').mkdir(parents=True)
    if a.cache_from:
        seed=a.cache_from.resolve();proof=json.loads((seed/'result.json').read_text())
        assert proof['server_exitcode']==0 and not proof.get('forced_shutdown')
        assert proof['config_hashes_before']==proof['config_hashes_after']
        assert proof['status_before']['version']==a.version
        assert proof['status_before']['extension_sha256']=='0ee0bc108087de7a3cd600362171207f820f18ef0e719a2b9d2a01bdcd3ce8a8'
        shutil.copytree(seed/'triton',out/'triton')
        shutil.copy2(seed/'tuning.bin',out/'tuning.bin')
        save(out/'cache-provenance.json',dict(source=str(seed),source_inference_passed=proof.get('passed',False),
            source_result_sha256=sha(seed/'result.json'),tuning_sha256=sha(out/'tuning.bin'),
            purpose='Same-wheel compiler reuse; every HTTP correctness request is rerun'))
    for name in ('serve_hy4_native.py','hy4_native_validation.py','v166_test_progress.py'):
        shutil.copy2(ROOT/'util'/name,stage/'util'/name)
    if a.tp_ranks:shutil.copy2(ROOT/'util/serve_hy4_tp.py',stage/'util/serve_hy4_tp.py')
    # Extend the existing authenticated observer only; inference operations are unchanged.
    server_source=stage/'util/serve_hy4_native.py'
    source=server_source.read_text()
    assert "g.num_draft_tokens=5 if body.get('draft') else 0" in source
    source=source.replace("g.num_draft_tokens=5 if body.get('draft') else 0",
                          "g.num_draft_tokens=3 if body.get('draft') else 0")
    server_source.write_text(source,encoding='utf-8')
    tp_source=stage/'util/serve_hy4_tp.py'
    source=tp_source.read_text()
    assert source.count('        native_plan.enabled=value')==1
    source=source.replace('        native_plan.enabled=value',
        '        native_plan.enabled=value\n        from exllamav3.modules import transformer\n        transformer._native_glm_enabled=value')
    anchor='def rank_status(context):'
    assert source.count(anchor)==1
    helper="""def validation_environment(context):
    import os, torch
    from exllamav3.util.openmp import openmp_status
    return dict(device=context['device'], pid=os.getpid(), torch_threads=torch.get_num_threads(),
        openmp=openmp_status(), environment={k:v for k,v in os.environ.items()
        if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_VISIBLE', 'TRITON_CACHE', 'OMP_', 'KMP_'))})


"""
    source=source.replace(anchor,helper+anchor)
    anchor="        result['tp']=last_ranks"
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+"\n        if not c.active_job_ids and (not c.generator or not c.generator.jobs):\n            result['worker_environment']=c.model.tp_worker_dispatch_wait_multi(c.model.active_devices+[-1],validation_environment,())")
    tp_source.write_text(source,encoding='utf-8')
    configs=[TABBY/'config.yml',TABBY/'api_tokens.yml']
    before={p.name:sha(p) for p in configs if p.exists()}
    env={k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}
    env.update(CUDA_VISIBLE_DEVICES='2,1,0',EXL3_NGRAM_STREAM='1',EXL3_NATIVE_PLAN='1',EXL3_WDDM_MEMORY='1',EXL3_TP_REDUCE_THREADS='1',
             PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',
             EXLLAMAV3_TUNE_CACHE=str(out/'tuning.bin'),TRITON_CACHE_DIR=str(out/'triton'))
    env.update(EXL3_OMP_BLOCKTIME_MS='0',EXL3_TP_DIRECT_AR='0',EXL3_NATIVE_GLM_BLOCK='1')
    if a.shared_stream=='main':env['EXL3_MOE_SHARED_STREAM']='0'
    command=[sys.executable,'-I',str(stage/'util/serve_hy4_native.py'),
        '--host','127.0.0.1','--port','5008','--model-name',MODEL,
        '--max-seq-len','65536','--cache-size','65536','--max-batch-size','1','--chunk-size','256',
        '--gpu-split','92','--draft-mode','mtp','--draft-num-tokens','3',
        '--dynamic-draft','false','--ngram-ram','false','--vision','false','--log-live-status','false','--log-generation-params','false',
        '--use-as-default','draft_mode','draft_num_tokens','dynamic_draft','max_batch_size','chunk_size','ngram_ram']
    if a.tp_ranks:
        command[2]=str(stage/'util/serve_hy4_tp.py')
        index=command.index('--gpu-split')
        command[index+1:index+2]=['88','88','0']
        command.extend(['tensor_parallel','tensor_parallel_backend','gpu_split'])
        command.extend(['--tensor-parallel','true','--tensor-parallel-backend','native'])
    key=yaml.safe_load((TABBY/'api_tokens.yml').read_text())['admin_key']
    report=dict(command=command,config_hashes_before=before,environment={k:v for k,v in env.items() if k.startswith(('EXL3_','EXLLAMAV3_','CUDA_','TRITON_','OMP_','KMP_','PYTHON','TORCH_'))})
    with httpx.Client(base_url='http://127.0.0.1:5008',headers={'Authorization':'Bearer '+key},timeout=10,trust_env=False) as client:
        try:client.get('/__validation/status')
        except httpx.ConnectError:pass
        else:raise RuntimeError('Port 5008 already occupied; leave its owner untouched')
        with (out/'server.log').open('w',encoding='utf-8') as log:
            process=subprocess.Popen(command,cwd=TABBY,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            report['pid']=process.pid
            try:
                deadline=time.monotonic()+900
                while True:
                    assert process.poll() is None,'Server exited before readiness; see server.log'
                    try:
                        r=client.get('/__validation/status');r.raise_for_status();status=r.json()
                        if status['model_loaded']:break
                    except (httpx.ConnectError,httpx.ReadTimeout):pass
                    assert time.monotonic()<deadline,'Readiness timeout'
                    time.sleep(2)
                assert status['version']==a.version,status['version']
                if a.tp_ranks:assert len(status['tp'])==a.tp_ranks
                assert status['extension_sha256']=='0ee0bc108087de7a3cd600362171207f820f18ef0e719a2b9d2a01bdcd3ce8a8'
                assert len(status['worker_environment'])==3
                for worker in status['worker_environment']:
                    assert worker['openmp']['actual_ms']==0 and worker['openmp']['successful']
                    for setting,value in env.items():
                        if setting.startswith(('EXL3_', 'CUDA_VISIBLE')):
                            assert worker['environment'][setting]==value,(setting,worker['device'])
                report['status_before']=status
                report['synchronized_concurrent_start']=a.synchronize_concurrent_start
                report.update(asyncio.run(cohorts(out,key,a.diagnose_batch3,a.synchronize_concurrent_start)));report['passed']=True
            finally:
                if process.poll() is None:
                    try:client.post('/__validation/shutdown',json={}).raise_for_status()
                    except httpx.HTTPError as error:report['shutdown_error']=type(error).__name__
                    try:process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        process.terminate();process.wait(timeout=30);report['forced_shutdown']=True
                report['server_exitcode']=process.returncode
                report['config_hashes_after']={p.name:sha(p) for p in configs if p.exists()}
                save(out/'result.json',report)
                assert report['config_hashes_after']==before,'Persistent config changed'
    assert report.get('passed') and process.returncode==0 and not report.get('forced_shutdown')
    print('HTTP diagnostic completed' if a.diagnose_batch3 else 'HTTP validation passed',flush=True)

if __name__=='__main__':main()
