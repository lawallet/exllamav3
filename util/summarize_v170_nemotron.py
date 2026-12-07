"""Compare matched fixed-round Nemotron controls, excluding priming and audits."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    groups, samples, inputs, settings = defaultdict(lambda:defaultdict(list)), {}, [], None
    for phase in ('baseline','candidate'):
        folder = getattr(args, phase)
        assert (folder/'final-tune.bin').exists(), 'Campaign has not completed'
        environment = json.loads((folder/'environment.json').read_text())
        selected = {k:environment[k] for k in ('python','torch','gpu','tune_input','cache_capacity','moe')}
        selected['args'] = {k:v for k,v in environment['args'].items() if k not in ('output','tune_from')}
        assert settings is None or settings == selected, 'Unmatched model or benchmark settings'
        settings = selected
        path = folder/'summary.json'
        data = path.read_bytes()
        rows = [r for r in json.loads(data) if r['repeat']>=0 and not any(r[k] for k in ('audit','trace','host'))]
        expected = len(selected['args']['contexts'].split(','))*len(selected['args']['batches'].split(','))*selected['args']['repeats']*2
        assert len(rows) == expected
        samples[phase] = rows
        inputs.append(dict(path=str(path),sha256=hashlib.sha256(data).hexdigest()))
        for row in rows:
            assert len(row['rounds']) == selected['args']['rounds']
            groups[row['context'],row['batch']][phase+('-native' if row['ir'] else '-stock')].append(row)
    summary = []
    for (context,batch), arms in sorted(groups.items()):
        result = dict(context=context,batch=batch,arms={})
        for arm, rows in arms.items():
            def median(fn): return statistics.median(fn(r) for r in rows)
            result['arms'][arm] = dict(samples=len(rows),
                aggregate_decode_tps=median(lambda r:r['tokens']/r['seconds']),
                decode_samples=[r['tokens']/r['seconds'] for r in rows],
                round_ms=median(lambda r:1000*r['seconds']/len(r['rounds'])),
                tokens=median(lambda r:r['tokens']),accepted=median(lambda r:sum(r['accepted'])),
                rejected=median(lambda r:sum(r['rejected'])),
                prefill_s=median(lambda r:r['prefill_seconds']),
                cohort_prefill_tps=median(lambda r:sum(r['prompt_tokens'])/r['prefill_seconds']),
                allocated_bytes=median(lambda r:r['allocated']),
                measured_window_peak_bytes=median(lambda r:r['peak_allocated']))
        def signatures(row): return {k:row[k] for k in ('prompt_tokens','begin','end','token_ids','accepted','rejected')}
        result['within_release_pair_equivalence'] = {
            phase:all(signatures(a)==signatures(b)
                      for a in arms[phase+'-stock'] for b in arms[phase+'-native'] if a['repeat']==b['repeat'])
            for phase in ('baseline','candidate')}
        result['cross_release_equivalence'] = all(signatures(a)==signatures(b)
            for mode in ('stock','native') for a in arms['baseline-'+mode] for b in arms['candidate-'+mode]
            if a['repeat']==b['repeat'])
        summary.append(result)
    result = dict(summary=summary,inputs=inputs,settings=settings,notes=[
        f"Measured decode windows contain {settings['args']['rounds']} verification rounds after {settings['args']['warmup']} warmup rounds; whole-request latency is not measured here.",
        'A priming pair per context/batch is excluded. Native assignment is ineligible for B1.',
        'Both releases seed private tuning files from the same recorded historical tuning input; Triton caches are private.',
        'Peak counters reset immediately before each measured window; allocations include resident arenas.'])
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    for row in summary:
        print(json.dumps(dict(context=row['context'],batch=row['batch'],
            tps={k:v['aggregate_decode_tps'] for k,v in row['arms'].items()},
            round_ms={k:v['round_ms'] for k,v in row['arms'].items()},
            cross_release_equivalence=row['cross_release_equivalence'])))


if __name__ == '__main__':
    main()
