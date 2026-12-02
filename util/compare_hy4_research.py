"""Compare matched saved HY4 requests, including exact audited state."""
import json
from pathlib import Path
import statistics
import sys

root = Path(sys.argv[1])
results = []
for path in sorted(root.glob('*nfalse.json')):
    other = path.with_name(path.name.replace('nfalse', 'ntrue'))
    if not other.exists():
        continue
    a, b = (json.loads(p.read_text()) for p in (path, other))
    if 'jobs' not in a:
        continue
    assert len(a['jobs']) == len(b['jobs'])
    for x, y in zip(a['jobs'], b['jobs']):
        assert x['tokens'] == y['tokens'], path.name
        assert (x['accepted'], x['rejected']) == (y['accepted'], y['rejected']), path.name
    audited = bool(a.get('audit'))
    if audited:
        assert a['audit']['logits'] == b['audit']['logits'], path.name
        assert a['cache_hashes'] == b['cache_hashes'], path.name
        assert len(b['audit']['stages']) == 42 * 4, path.name
        assert all(v > 0 for v in b['audit']['stages'].values())
        assert len(b['native']) == 42
    def metrics(d):
        jobs = d['jobs']
        return dict(aggregate_tps=sum(j['job']['new_tokens']-1 for j in jobs)/max(j['job']['time_generate'] for j in jobs),
                    per_session_tps=[(j['job']['new_tokens']-1)/j['job']['time_generate'] for j in jobs],
                    ttft_s=[j['ttft'] for j in jobs], allocated_bytes=[g['allocated'] for g in d['memory']['gpu']],
                    host_rss_bytes=d['memory']['process']['rss'])
    ma, mb = metrics(a), metrics(b)
    results.append(dict(name=path.stem.replace('-nfalse',''), tokens_exact=True, acceptance_exact=True,
                        audit_exact=audited, stock=ma, native=mb,
                        change_percent=100*(mb['aggregate_tps']/ma['aggregate_tps']-1)))
(root/'comparisons.json').write_text(json.dumps(results, indent=2))
for r in results:
    print(r['name'], round(r['stock']['aggregate_tps'],3), round(r['native']['aggregate_tps'],3),
          round(r['change_percent'],2), 'audit exact' if r['audit_exact'] else 'tokens exact')
