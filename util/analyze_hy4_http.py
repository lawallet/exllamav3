"""Summarize preserved HTTP scheduling diagnostics and final installed validation."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'native-results/hy4-native'
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def save(path,value):path.write_text(json.dumps(value,indent=2))
def jobs(row):return sorted(row['diagnostics']['state']['jobs'],key=lambda j:j['ids'][0])
def slots(row):
    return [(j['serial'],j['ids'][0][:j['prompt_tokens']])
            for j in sorted(jobs(row),key=lambda j:j['serial'])]

diagnostic=ROOT/'http-batch3-diagnostic'
runs=[read(diagnostic/(name+'.json')) for name in
      ('batch3-stock-r0','batch3-stock-r1','batch3-native-r2','batch3-native-r3')]
comparisons=[]
for i,a in enumerate(runs):
    for b in runs[i+1:]:
        schedule=a['diagnostics']['state']['schedule']==b['diagnostics']['state']['schedule']
        mapping=slots(a)==slots(b)
        comparisons.append(dict(left=a['name'],right=b['name'],
            tokens_exact=[j['ids'] for j in jobs(a)]==[j['ids'] for j in jobs(b)],
            numeric_schedule_equal=schedule,prompt_slot_mapping_equal=mapping,
            equivalent_execution_schedule=schedule and mapping))
save(diagnostic/'comparisons-with-prompt-slots.json',comparisons)
print('Diagnostic:',json.dumps(comparisons))

root=ROOT/'http-final'
if not (root/'result.json').exists():raise SystemExit('Final HTTP campaign not complete')
result=read(root/'result.json');proof=read(ROOT/'package/installed-proof.json')
assert result['passed'] and result['server_exitcode']==0 and not result.get('forced_shutdown')
assert result['synchronized_concurrent_start']
assert result['config_hashes_before']==result['config_hashes_after']
for status in (result['status_before'],result['final_status']):
    assert status['extension_sha256']==proof['extension_sha256']
    assert status['version']==proof['version']
    assert status['visible']=='2,1,0'
    assert len(status['ngrams'])==4 and all(g['mode']=='trellis_disk' for g in status['ngrams'])
assert all(p['tokens_exact'] for p in result['pairs'])
rows=[]
for label in ('warm','ordinary','batch2','batch3','long'):
    paired=[read(root/(label+'-'+mode+'.json')) for mode in ('stock','native')]
    a,b=paired
    assert [j['ids'] for j in jobs(a)]==[j['ids'] for j in jobs(b)]
    if label in ('batch2','batch3'):
        assert slots(a)==slots(b)
        assert a['diagnostics']['state']['schedule']==b['diagnostics']['state']['schedule']
    for run in paired:
        js=jobs(run)
        rows.append(dict(name=run['name'],batch=len(js),
            prompt_tokens=[j['prompt_tokens'] for j in js],new_tokens=[j['new_tokens'] for j in js],
            per_job_tps=[(j['new_tokens']-1)/j['time_generate'] for j in js],
            aggregate_tps=sum(j['new_tokens']-1 for j in js)/max(j['time_generate'] for j in js),
            request_wall_seconds=[q['wall'] for q in run['requests']]))
stream=[read(root/(name+'.json')) for name in ('stream-stock','stream-native')]
assert jobs(stream[0])[0]['ids']==jobs(stream[1])[0]['ids']
assert all(jobs(r)[0]['new_tokens']==128 for r in stream)
def replay_count(row):
    return sum(p['replays'] for ps in row['diagnostics']['status']['native'].values() for p in ps)
for label in ('ordinary','batch2','batch3','long'):
    a,b=[read(root/(label+'-'+mode+'.json')) for mode in ('stock','native')]
    assert replay_count(b)>replay_count(a),label
summary=dict(passed=True,extension_sha256=proof['extension_sha256'],rows=rows,
    pairs=result['pairs'],requests=18,generated_tokens=4224,
    concurrent_start='Test-only enrollment barrier; matching prompt order and full recorded schedules.',
    unrestricted_repeat_note='Stock and native HTTP repeats differ when admission/slot schedules differ; see diagnostic artifacts.',
    persistent_configs_unchanged=True,normal_shutdown=True)
save(root/'summary.json',summary)
print(json.dumps(summary,indent=2))
