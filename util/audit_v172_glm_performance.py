"""Audit saved GLM generator controls without rerunning inference."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();records=[];hashes={}
    def read(path):
        data=path.read_bytes();hashes[str(path.relative_to(root))]=hashlib.sha256(data).hexdigest()
        return json.loads(data)
    required=dict(CUDA_VISIBLE_DEVICES='2,1,0',EXL3_WDDM_MEMORY='1',EXL3_NATIVE_PLAN='1',
                  EXL3_TP_REDUCE_THREADS='1',EXL3_NGRAM_STREAM='1',EXL3_OMP_BLOCKTIME_MS='0')
    sources=('original-mtp-control','cpu-policy-mtp','mtp-cache-selection-control',
             'mtp-original-cache-control','mtp-fresh-cooperative-control','mtp-fresh-start-repeat',
             'original-glm-restart-1','original-glm-restart-2')
    pairs=0;measured_pairs=0
    for source in sources:
        folder=root/source;complete=read(folder/'complete.json');assert complete['success']
        specs=read(folder/'requests.json');assert complete['requests']==len(specs)
        rows={}
        for spec in specs:
            row=read(folder/(spec['name']+'.json'));rows[spec['name']]=row
            assert not any(row['instrumented'].values()) and row['same_configuration_exact']
            assert row['settings']==spec and row['job']['new_tokens']==spec['tokens']
            assert len(row['runtime'])==3 and len(row['runtime_after'])==3
            for worker in row['runtime']:
                assert worker['milliseconds']==0 and worker['torch_threads']==56
                assert all(worker['environment'][key]==value for key,value in required.items())
                if not source.startswith('original-'):
                    assert worker['environment']['EXL3_TP_DIRECT_AR']=='0'
                    assert worker['environment']['EXL3_MOE_SHARED_STREAM']=='0'
            assert all(worker['milliseconds']==0 for worker in row['runtime_after'])
            def blocks(snapshot):
                return {(r['rank'],b['key']):b for r in snapshot['tp'] for b in r['blocks']}
            before,after=blocks(row['graph_before']),blocks(row['graph_after'])
            assert before.keys()==after.keys() and len(after)==90
            executions=[]
            for key in after:
                count=after[key]['executions']-before[key]['executions']
                replay=after[key]['graph_replays']-before[key]['graph_replays']
                assert (count>0)==spec['native'] and replay==2*count
                if not spec['warm']:
                    assert after[key]['graph_captures']==before[key]['graph_captures']
                executions.append(count)
            assert len(set(executions))==1
            records.append(dict(source=source,name=spec['name'],warm=spec['warm'],native=spec['native'],
                context=spec['context'],drafts=spec['drafts'],dynamic=spec['dynamic'],
                tokens=spec['tokens'],prefill=row['job']['time_prefill'],
                decode_tps=spec['tokens']/row['job']['time_generate'],accepted=row['accepted'],
                rejected=row['rejected'],rounds=len(row['draft_stats']),
                native_executions=sum(executions)))
        for name,a in rows.items():
            if not name.endswith('-stock'):continue
            b=rows[name.removesuffix('-stock')+'-native']
            assert all(a[key]==b[key] for key in ('ids','accepted','rejected','draft_stats','calibration_before'))
            pairs+=1;measured_pairs+=not a['warm']
    result=dict(paired_correctness=True,requests=len(records),pairs=pairs,measured_pairs=measured_pairs,
        records=records,source_hashes=hashes,no_measured_hc_recaptures=True,performance_recovery_confirmed=False,
        qualification='The selected existing policies restore typical raw, MTP and installed API throughput. '
                      'Intermittent slower processes remain under investigation; successful runs do not establish stable recovery. '
                      'The manually changed cooperative cache is diagnostic only and is not installed.')
    (root/'mtp-policy-summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({key:result[key] for key in ('paired_correctness','requests','pairs','measured_pairs')}))


if __name__=='__main__':main()
