"""Summarize saved HY4 measurements without loading model weights."""
import collections,json,pstats,statistics,sys
from pathlib import Path
root=Path(sys.argv[1]); result={}
for directory in [root,*[p for p in root.iterdir() if p.is_dir()]]:
    rows=[]
    for p in directory.glob('*.json'):
        if p.stat().st_size>200_000_000: continue
        d=json.loads(p.read_text(encoding='utf-8-sig'))
        if not isinstance(d,dict) or 'jobs' not in d:continue
        jobs=d['jobs']; per=[(j['job']['new_tokens']-1)/j['job']['time_generate'] for j in jobs]
        gaps=[b[0]-a[0] for j in jobs for a,b in zip(j['arrivals'],j['arrivals'][1:])]
        rows.append(dict(name=p.stem,settings=d['spec'],wall_s=d['wall_s'],cpu_cores=d['cpu_s']/d['wall_s'],
            per_session_tps=per,aggregate_decode_tps=sum(j['job']['new_tokens']-1 for j in jobs)/max(j['job']['time_generate'] for j in jobs),
            end_to_end_tps=sum(j['job']['new_tokens'] for j in jobs)/d['wall_s'],ttft=[j['ttft'] for j in jobs],
            prefill=[dict(tokens=j['job']['prompt_tokens'],cached=j['job']['cached_tokens'],seconds=j['job']['time_prefill']) for j in jobs],
            median_iteration_gap_ms=statistics.median(gaps)*1000 if gaps else None,
            gpu_allocated=[g['allocated'] for g in d['memory']['gpu']],rss=d['memory']['process']['rss'],
            accepted=[j['accepted'] for j in jobs],rejected=[j['rejected'] for j in jobs]))
    if rows:result[directory.name]=rows
    for p in directory.glob('*.prof'):
        s=pstats.Stats(str(p)); stats=[]
        for (file,line,name),(cc,nc,tt,ct,callers) in s.stats.items():
            stats.append(dict(file=file,line=line,name=name,calls=nc,self_s=tt,cumulative_s=ct))
        (directory/(p.stem+'-cpu-summary.json')).write_text(json.dumps(sorted(stats,key=lambda x:x['cumulative_s'],reverse=True),indent=2))
    for p in directory.glob('*-trace.json'):
        data=json.loads(p.read_text()); events=data['traceEvents']; groups=collections.defaultdict(lambda:[0,0.])
        intervals=[]
        for e in events:
            if e.get('ph')!='X':continue
            cat=e.get('cat','');name=e.get('name','')
            if cat in ('kernel','gpu_memcpy','gpu_memset'):
                groups[(cat,name)][0]+=1;groups[(cat,name)][1]+=e.get('dur',0)
                intervals.append((e['ts'],e['ts']+e.get('dur',0)))
            elif cat=='cuda_runtime':groups[(cat,name)][0]+=1;groups[(cat,name)][1]+=e.get('dur',0)
        merged=[]
        for lo,hi in sorted(intervals):
            if merged and lo<=merged[-1][1]:merged[-1][1]=max(hi,merged[-1][1])
            else:merged.append([lo,hi])
        summary=dict(gpu_activity_union_us=sum(b-a for a,b in merged),gpu_span_us=merged[-1][1]-merged[0][0] if merged else 0,
            operations=[dict(category=k[0],name=k[1],count=v[0],sum_us=v[1]) for k,v in sorted(groups.items(),key=lambda x:x[1][1],reverse=True)])
        (directory/(p.stem.replace('-trace','')+'-gpu-summary.json')).write_text(json.dumps(summary,indent=2))
(root/'summary.json').write_text(json.dumps(result,indent=2))
for topology,rows in result.items():
    for r in rows: print(topology,r['name'],round(r['aggregate_decode_tps'],3),round(r['wall_s'],3))
