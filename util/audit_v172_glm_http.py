"""Read-only completion audit of the installed GLM HTTP fixture."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();root=args.directory.resolve();hashes={}
    def read(name):
        path=root/name;data=path.read_bytes();hashes[name]=hashlib.sha256(data).hexdigest()
        return json.loads(data)
    result=read('result.json')
    assert result['server_exitcode']==0 and not result.get('forced_shutdown')
    assert result['config_hashes_before']==result['config_hashes_after']
    expected={
        'CUDA_VISIBLE_DEVICES':'2,1,0','EXL3_WDDM_MEMORY':'1','EXL3_NATIVE_PLAN':'1',
        'EXL3_NATIVE_GLM_BLOCK':'1','EXL3_TP_REDUCE_THREADS':'1','EXL3_NGRAM_STREAM':'1',
        'EXL3_OMP_BLOCKTIME_MS':'0','EXL3_TP_DIRECT_AR':'0','EXL3_MOE_SHARED_STREAM':'0',
    }
    assert all(result['environment'][k]==v for k,v in expected.items())
    def status(value):
        assert value['version']=='1.7.2+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.2'
        assert value['extension_sha256']=='0ee0bc108087de7a3cd600362171207f820f18ef0e719a2b9d2a01bdcd3ce8a8'
        assert len(value['worker_environment'])==3 and len(value['tp'])==2
        for worker in value['worker_environment']:
            assert worker['openmp']['actual_ms']==0 and worker['openmp']['successful']
            assert worker['torch_threads']==56
            assert all(worker['environment'][k]==v for k,v in expected.items())
        assert all(len(rank['blocks'])==45 for rank in value['tp'])
    status(result['status_before'])
    def activity(row,native):
        before=row['control'];after=row['diagnostics']['status'];status(after)
        def blocks(value):
            return {(r['rank'],b['key']):b for r in value['tp'] for b in r['blocks']}
        a,b=blocks(before),blocks(after);assert a.keys()==b.keys() and len(b)==90
        counts=[]
        for key in b:
            executions=b[key]['executions']-a[key]['executions']
            replays=b[key]['graph_replays']-a[key]['graph_replays']
            assert (executions>0)==native and replays==2*executions
            counts.append(executions)
        assert len(set(counts))==1
        return sum(counts)
    cases=[];requests=0;tokens=0
    for label,count,drafts in [('warm',64,0),('ordinary',512,0),('mtp-warm',128,3),
                               ('mtp',512,3),('long',128,0),('stream',128,0)]:
        rows=[read(label+'-'+mode+'.json') for mode in ('stock','native')]
        jobs=[];measurements=[]
        for native,row in zip((False,True),rows):
            assert row['control']['generator']['drafts']==drafts
            assert len(row['diagnostics']['state']['jobs'])==1
            job=row['diagnostics']['state']['jobs'][0];jobs.append(job)
            assert job['new_tokens']==count
            if label!='stream':
                assert len(row['requests'])==1
                assert row['requests'][0]['response']['usage']['completion_tokens']==count
            else:
                assert row['chunks']
            if label=='long':assert job['prompt_tokens']>=8192
            executions=activity(row,native)
            measurements.append(dict(native=native,prompt_tokens=job['prompt_tokens'],
                decode_tps=(count-1)/job['time_generate'],accepted=job['accepted'],
                rejected=job['rejected'],rounds=len(job['draft_stats']),native_executions=executions))
            requests+=1;tokens+=count
        assert all(jobs[0][k]==jobs[1][k] for k in ('ids','accepted','rejected','draft_stats'))
        if label=='stream':
            def content(row):
                return ''.join(c.get('delta',{}).get('content','') or ''
                               for chunk in row['chunks'] for c in chunk.get('choices',[]))
            assert content(rows[0])==content(rows[1]) and content(rows[1])
        cases.append(dict(case=label,tokens_exact=True,acceptance_exact=True,measurements=measurements))
    audit=dict(passed=True,requests=requests,tokens=tokens,cases=cases,source_hashes=hashes,
        server_exitcode=0,persistent_config_unchanged=True,
        qualification='Original client completed all requests, then its final summary read a nonexistent rank-level graph_replays field. This corrected postcheck verifies every per-block execution/replay delta from saved records; no inference is simulated or rerun.')
    (root/'completion-audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=True,requests=requests,tokens=tokens)))


if __name__=='__main__':main()
