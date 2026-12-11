"""Run matched real HTTP cohorts against the installed HY4 candidate."""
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
MODEL='turboderp_Hy4-flash-exl3_sc_4.00bpw'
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
        # Warm both paths; separate correctness/performance claims use offline sustained runs.
        # Current Tabby loads MTP independently; HY4 DFly requires target-attached
        # loading. Validate that component through the installed engine harness,
        # without disguising a serving-backend adaptation as normal HTTP support.
        cases=[('warm',1,False,64,False),('ordinary',1,False,512,False),
               ('batch2',2,False,256,False),('batch3',3,False,256,False),('long',1,False,128,True)]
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
                assert control['generator']['drafts']==(5 if draft else 0)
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
                    assert all(len(rank['blocks'])==42 for rank in diagnostics['status']['tp'])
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
            await post('/__validation/control',dict(name=name,native=native,draft=False))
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
            row=dict(name=name,chunks=chunks,wall=time.perf_counter()-start,diagnostics=diagnostics)
            save(out/(name+'.json'),row);streamed.append(row)
            print('HTTP',name,'SSE complete',flush=True)
        def content(row):
            return ''.join(choice.get('delta',{}).get('content','') or ''
                           for chunk in row['chunks'] for choice in chunk.get('choices',[]))
        assert content(streamed[0])==content(streamed[1]) and content(streamed[1])
        assert streamed[0]['diagnostics']['state']['jobs'][0]['ids']==streamed[1]['diagnostics']['state']['jobs'][0]['ids']
        pairs.append(dict(case='stream',batch=1,draft=False,tokens_exact=True,content_exact=True))
        final=streamed[-1]['diagnostics']['status']
        assert final['native'] and final['regions']
        assert len(final['ngrams'])==4 and all(g['mode']=='trellis_disk' for g in final['ngrams']),final['ngrams']
        save(out/'parity.json',pairs)
        return dict(pairs=pairs,final_status=final)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--diagnose-batch3',action='store_true')
    p.add_argument('--synchronize-concurrent-start',action='store_true')
    p.add_argument('--tp-ranks',type=int,choices=(2,3))
    p.add_argument('--version',default=VERSION)
    a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    stage=out/'harness';(stage/'util').mkdir(parents=True)
    for name in ('serve_hy4_native.py','hy4_native_validation.py','v166_test_progress.py'):
        shutil.copy2(ROOT/'util'/name,stage/'util'/name)
    if a.tp_ranks:shutil.copy2(ROOT/'util/serve_hy4_tp.py',stage/'util/serve_hy4_tp.py')
    configs=[TABBY/'config.yml',TABBY/'api_tokens.yml']
    before={p.name:sha(p) for p in configs if p.exists()}
    env={k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}
    env.update(CUDA_VISIBLE_DEVICES='2,1,0',EXL3_NGRAM_STREAM='1',EXL3_NATIVE_PLAN='1',EXL3_WDDM_MEMORY='1',EXL3_TP_REDUCE_THREADS='1',
             PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',
             EXLLAMAV3_TUNE_CACHE=str(out/'tuning.bin'),TRITON_CACHE_DIR=str(out/'triton'))
    for feature in ('GRAPHS','COMPILED_GUARDS','REGIONS','WIDE_REGIONS','AUX','INDEX_UPDATE',
                    'DFLY','TILE_MERGE','POOL_EXPAND'):
        env['EXL3_NATIVE_HY4_'+feature]='1'
    command=[sys.executable,'-I',str(stage/'util/serve_hy4_native.py'),
        '--host','127.0.0.1','--port','5008','--model-name',MODEL,
        '--max-seq-len','16384','--cache-size','49152','--max-batch-size','3',
        '--gpu-split','92','--draft-mode','disabled','--draft-num-tokens','0',
        '--dynamic-draft','false','--ngram-ram','false','--vision','false','--log-live-status','false','--log-generation-params','false',
        '--use-as-default','draft_mode','draft_num_tokens','dynamic_draft','max_batch_size','chunk_size','ngram_ram']
    if a.tp_ranks:
        command[2]=str(stage/'util/serve_hy4_tp.py')
        index=command.index('--gpu-split')
        command[index+1:index+2]=['90','90','0' if a.tp_ranks==2 else '44']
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
                assert len(status['ngrams'])==4 and all(g['mode']=='trellis_disk' for g in status['ngrams']),status['ngrams']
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
