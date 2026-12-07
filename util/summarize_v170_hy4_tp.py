"""Verify sustained HY4 TP execution and compare paired release measurements."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parents[1]/'native-results/v1.7.0-integration'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify(root, specs, ranks):
    assert read(root/'complete.json')['success']
    initial = read(root/'ranks.json')
    assert len(initial) == ranks
    previous = {(r['rank'], b['key']): (b['executions'], b['graph_replays'])
                for r in initial for b in r['production_native']['blocks']}
    assert len(previous) == ranks*42
    records = {s['name']: read(root/(s['name']+'.json')) for s in specs}
    proof = []
    for name, row in sorted(records.items(), key=lambda item:item[1]['start_ns']):
        spec = row['spec']
        assert spec == next(s for s in specs if s['name'] == name)
        assert len(row['jobs']) == spec['concurrency']
        assert all(j['job']['new_tokens'] == spec['tokens'] for j in row['jobs'])
        assert len(row['rank_evidence']) == ranks
        observed = set()
        expected = spec['tokens'] if spec['native'] else 0
        for rank in row['rank_evidence']:
            blocks = rank['production_native']['blocks']
            assert {b['key'] for b in blocks} == {f'model.layers.{i}' for i in range(42)}
            for block in blocks:
                key = rank['rank'], block['key']
                observed.add(key)
                counts = block['executions'], block['graph_replays']
                delta = tuple(a-b for a,b in zip(counts, previous[key]))
                assert delta == (expected, 2*expected), (name, key, delta, expected)
                if spec['native']:
                    assert block['plan_types'] == ['NativeCapturedBlock'], (name, key)
                previous[key] = counts
        assert observed == set(previous)
        prompts = read(root/(name+'-prompts.json'))
        if spec.get('context'):
            assert all(len(p[0]) == spec['context'] for p in prompts)
            assert len({tuple(p[0][:256]) for p in prompts}) == spec['concurrency'], 'Shared long-context prefix'
            assert all(j['job']['cached_tokens'] == 0 for j in row['jobs']), 'Unexpected prefix reuse'
        proof.append(dict(case=name, native=spec['native'], ranks=ranks,
                          executions_per_block=expected, graph_replays_per_block=2*expected))
    pairs = []
    for spec in specs:
        if spec['native']:
            continue
        name = spec['name']
        native_name = name.removesuffix('-stock')+'-native'
        left, right = records[name], records[native_name]
        assert read(root/(name+'-prompts.json')) == read(root/(native_name+'-prompts.json'))
        for a,b in zip(left['jobs'], right['jobs']):
            for field in ('tokens','accepted','rejected','draft_stats'):
                assert a[field] == b[field], (name, field)
        pairs.append(dict(stock=name, native=native_name, tokens_exact=True, acceptance_exact=True))
    assert len(pairs)*2 == len(specs)
    (root/'verified-release.json').write_text(json.dumps(dict(execution=proof, pairs=pairs), indent=2))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranks', type=int, choices=(2,3), required=True)
    parser.add_argument('--verify-root', type=Path, help='Verify one completed run without comparing releases')
    parser.add_argument('--spec', type=Path, default=BASE/'hy4-tp-spec.json')
    args = parser.parse_args()
    specs = read(args.spec)
    if args.verify_root:
        verify(args.verify_root, specs, args.ranks)
        print('Verified HY4 TP', args.ranks, len(specs), 'cohorts')
        return
    records, plans, groups, sources, prompts = {}, {}, defaultdict(lambda:defaultdict(list)), [], {}
    for phase in ('baseline','candidate'):
        root = BASE/(phase+'-extra')/'hy4-tp-controls'/f'hy4-bench-tp{args.ranks}'
        records[phase] = verify(root, specs, args.ranks)
        plans[phase] = read(root/'tp-allocation.json')
        prompts[phase] = {s['name']:read(root/(s['name']+'-prompts.json')) for s in specs}
        for spec in specs:
            name = spec['name']
            if '-r-1-' in name:
                continue
            assert spec['tokens'] == 512 and not spec.get('audit')
            row = records[phase][name]
            key = f'b{spec["concurrency"]}-c{spec.get("context",0)}'
            jobs = row['jobs']
            sample = dict(source=str(root/(name+'.json')),
                cohort_tps=sum(j['job']['new_tokens'] for j in jobs)/row['wall_s'], wall_s=row['wall_s'],
                parent_cpu_s=row['cpu_s'], tree_cpu_s=row['cpu_tree_s'],
                allocated_bytes=sum(r['allocated'] for r in row['rank_evidence']),
                request_peak_bytes=sum(r['peak'] for r in row['rank_evidence']),
                per_job_decode_tps=[(j['job']['new_tokens']-1)/j['job']['time_generate'] for j in jobs],
                per_job_prefill_s=[j['job']['time_prefill'] for j in jobs],
                per_job_prefill_tps=[(j['job']['prompt_tokens']-j['job']['cached_tokens'])/j['job']['time_prefill'] for j in jobs],
                per_job_ttft_s=[j['ttft'] for j in jobs])
            groups[key][phase+('-native' if spec['native'] else '-stock')].append(sample)
            sources.append(dict(path=sample['source'], sha256=hashlib.sha256(Path(sample['source']).read_bytes()).hexdigest()))
    assert plans['baseline'] == plans['candidate'], 'Unmatched TP allocation'
    assert prompts['baseline'] == prompts['candidate'], 'Unmatched prompt tokens'
    summary = []
    for key, arms in groups.items():
        medians = {}
        for arm, samples in arms.items():
            result = dict(samples=len(samples))
            for field in samples[0]:
                if field == 'source':
                    continue
                values = [s[field] for s in samples]
                result[field] = ([statistics.median(v) for v in zip(*values)] if isinstance(values[0],list)
                                 else statistics.median(values))
            medians[arm] = result
        selected = [s for s in specs if '-r-1-' not in s['name'] and f'b{s["concurrency"]}-c{s.get("context",0)}' == key]
        exact = all([j['tokens'] for j in records['baseline'][s['name']]['jobs']] ==
                    [j['tokens'] for j in records['candidate'][s['name']]['jobs']] for s in selected)
        summary.append(dict(workload=key, medians=medians, cross_release_tokens_exact=exact,
            baseline_speedup=medians['baseline-native']['cohort_tps']/medians['baseline-stock']['cohort_tps'],
            candidate_speedup=medians['candidate-native']['cohort_tps']/medians['candidate-stock']['cohort_tps']))
    result = dict(ranks=args.ranks, allocation_identical=True, summary=summary, samples=groups, sources=sources,
        notes=['Two short and one long measured cohort per arm; 64-token warmups excluded.',
               'All long sessions have independent first pages and no cached prompt tokens.',
               'Rank peak counters reset per cohort; plans remain resident in stock arms.',
               'The rank list includes the parent/output rank. Summed per-rank allocator peaks need not occur simultaneously and are not an NVML device-memory peak.',
               'CPU tree covers processes present at both endpoints; transient compiler CPU is excluded.'])
    path = BASE/f'hy4-tp{args.ranks}-comparison.json'
    path.write_text(json.dumps(result,indent=2))
    print(path)


if __name__ == '__main__':
    main()
