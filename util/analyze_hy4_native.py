"""Verify paired raw HY4 results and summarize diagnostic CUDA timelines."""
import collections
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'native-results/hy4-native'
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def save(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')

pairs={
 'compiled':[('stock-r0','native-python-guards-r0')],
 'regions':[('stock-r1','combined-r0'),('stock-r1','combined-r1'),('coding-stock','combined-coding'),
            ('stock-8k','combined-8k'),('audit-stock','audit-combined')],
 'native-region-v2':[('stock-r0','region-r0'),('stock-r0','region-r1'),('stock-r0','region-plus'),
             *[(f'audit-stock{s}',f'audit-region{s}') for s in ('','-b2','-b3')]],
 'aux-draft':[('stock-r0','all-r0'),('stock-r0','all-r1'),('coding-stock','coding-all'),('audit-stock','audit-all'),
              ('long-control','long-expand'),('long-control-r1','long-expand-r1'),
              ('long-audit-stock','long-audit-expand'),('draft-stock','draft-all'),
              ('draft-creative-stock','draft-creative-all'),
              *[(f'draft-audit-b{b}-stock',f'draft-audit-b{b}-all') for b in (1,2,3)]]}
pairs['indexer-stateful']=[('long-control-r0','long-indexer-r0'),('long-control-r1','long-indexer-r1'),
    ('long-audit-control','long-audit-indexer'),('control-r0','update-r0'),('control-r0','update-r1'),
    ('update-audit-control','update-audit'),('draft-control','draft-correct'),('draft-control','draft-update'),
    ('draft-control','draft-both'),('draft-audit-control','draft-audit-both')]
pairs['native-stateful']=[('stock','full-r0'),('stock','full-r1'),('audit-stock','audit-full'),
    ('audit-long-stock','audit-long-full'),('draft-stock','draft-full-r0'),('draft-stock','draft-full-r1'),
    *[(f'draft-audit-b{b}-stock',f'draft-audit-b{b}-full') for b in (1,2,3)]]
checks=[]
pairs['padded-table']=[('r0-control','r0-native'),('r1-control','r1-native'),('audit-stock','audit-native')]
pairs['wide-region']=[(f'b{b}-control-r{r}',f'b{b}-wide-r{r}') for b in (2,3) for r in (0,1)]+[
    (f'b{b}-audit-control',f'b{b}-audit-wide') for b in (2,3)]
pairs['native-wide']=pairs['wide-region']+[('b3-audit-control','b3-audit-wide-drop')]
pairs['tiled-merge']=[('control-r0','merge-r0'),('control-r1','merge-r1'),('audit-control','audit-merge')]
# native-tiled was a fallback-only rollout; keep its artifacts but do not report
# its timing as an optimization. indexer-final proves the corrected active path.
pairs['indexer-final']=[('control-r0','merge-r0'),('audit-control','audit-merge'),('audit-control','audit-merge-drop'),
    ('own-control-r0','own-expand-r0'),('own-control-r1','own-expand-r1'),('own-audit-control','own-audit-expand')]
pairs['selection-final']=[(f'ctx{c}-{a}',f'ctx{c}-{b}') for c in (8192,131072)
    for a,b in [('control','all'),('audit-control','audit-all')]]+[('ctx131072-audit-control','ctx131072-audit-all-drop')]
for campaign in ('final-short','final-long','installed-smoke','installed-long'):
    pairs[campaign]=[(p.stem,p.stem.removesuffix('-stock')+'-native')
        for p in (ROOT/campaign).glob('*-stock.json')
        if not p.stem.startswith('warm') and (ROOT/campaign/(p.stem.removesuffix('-stock')+'-native.json')).exists()]
for folder,cohort in pairs.items():
    for left,right in cohort:
        a_path=ROOT/folder/(left+'.json');b_path=ROOT/folder/(right+'.json')
        if not a_path.exists() or not b_path.exists():continue
        a,b=read(a_path),read(b_path)
        def tps(d):return sum(j['job']['new_tokens']-1 for j in d['jobs'])/max(j['job']['time_generate'] for j in d['jobs'])
        result=dict(folder=folder,control=left,candidate=right,stock_tps=tps(a),candidate_tps=tps(b),
                    gain_percent=100*(tps(b)/tps(a)-1),
                    tokens_equal=[j['tokens'] for j in a['jobs']]==[j['tokens'] for j in b['jobs']],
                    acceptance_equal=[(j['accepted'],j['rejected'],j['draft_stats']) for j in a['jobs']]==
                                     [(j['accepted'],j['rejected'],j['draft_stats']) for j in b['jobs']])
        if (folder=='indexer-stateful' and right.startswith('long-indexer')) or (folder=='aux-draft' and right.startswith('long-expand')):
            result.update(candidate_active=False,note='Ineligible own-pool geometry: fallback-only timing, not optimization evidence.')
        if folder=='selection-final':
            entries=read(ROOT/folder/(right+'-native-regions.json'))
            assert any('pool_expand' in e['specialization'] and e['replays']>0 for e in entries),right
            result['candidate_active']=True
        if folder=='indexer-final' and right.startswith(('merge','audit-merge')):
            entries=read(ROOT/folder/(right+'-native-regions.json'))
            assert any('tile_merge' in e['specialization'] and e['replays']>0 for e in entries),right
            result['candidate_active']=True
        if folder=='indexer-final' and right.startswith(('own-expand','own-audit-expand')):
            assert read(ROOT/folder/(right+'-execution.json'))['own_expand_calls']>0,right
            result['candidate_active']=True
        if a.get('audit'):
            result['logits_equal']=a['audit']['logits']==b['audit']['logits']
            result['cache_equal']=a['cache_hashes']==b['cache_hashes']
        if folder.startswith('installed-'):
            for run in (a,b):
                assert len(run['ngrams'])==4 and all(g['mode']=='trellis_disk' for g in run['ngrams'])
            replay_count=lambda run:sum(p['replays'] for plans in run['native'].values() for p in plans)
            assert replay_count(b)>0,right
            if not a.get('audit'):
                assert replay_count(b)>replay_count(a),right+' no new native block replays'
            if folder=='installed-long':
                entries=read(ROOT/folder/(right+'-native-regions.json'))
                assert sum('pool_expand' in e['specialization'] and e['replays']>0 for e in entries)==12
                if '131072' in right:
                    assert any('tile_merge' in e['specialization'] and e['replays']>0 for e in entries)
            result['candidate_active']=True
        checks.append(result)
save(ROOT/'paired-parity.json',checks)
for c in checks:print(c['folder'],c['candidate'],round(c['candidate_tps'],2),
    {k:v for k,v in c.items() if k.endswith('_equal')},flush=True)

trace_paths=[*(ROOT/'native-region-v2').glob('*-trace-trace.json'),*(ROOT/'long-profile').glob('*-trace.json'),
             *(ROOT/'installed-long').glob('*-trace-native-trace.json')]
for path in ([] if '--skip-trace' in sys.argv else trace_paths):
    events=read(path)['traceEvents'];groups=collections.defaultdict(lambda:[0,0.]);intervals=[]
    for e in events:
        if e.get('ph')!='X':continue
        cat=e.get('cat','')
        if cat in ('kernel','gpu_memcpy','gpu_memset'):
            groups[(cat,e.get('name',''))][0]+=1;groups[(cat,e.get('name',''))][1]+=e.get('dur',0)
            intervals.append((e['ts'],e['ts']+e.get('dur',0)))
        elif cat=='cuda_runtime':
            groups[(cat,e.get('name',''))][0]+=1;groups[(cat,e.get('name',''))][1]+=e.get('dur',0)
    merged=[]
    for lo,hi in sorted(intervals):
        if merged and lo<=merged[-1][1]:merged[-1][1]=max(hi,merged[-1][1])
        else:merged.append([lo,hi])
    result=dict(note='Instrumented timeline only; profiler observer cost is substantial. Not steady-state GPU utilization.',
        span_us=merged[-1][1]-merged[0][0] if merged else 0,active_union_us=sum(b-a for a,b in merged),
        gaps_over_100us=sum(a-previous[1]>100 for previous,(a,b) in zip(merged,merged[1:])),
        operations=[dict(category=k[0],name=k[1],count=v[0],sum_us=v[1])
                    for k,v in sorted(groups.items(),key=lambda p:p[1][1],reverse=True)])
    save(path.with_name(path.stem+'-summary.json'),result)
    print(path.name,result['span_us'],result['active_union_us'],flush=True)
assert all(v for c in checks for k,v in c.items() if k.endswith('_equal')),'Parity discrepancy; inspect paired-parity.json'
