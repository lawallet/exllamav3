"""Compare completed validate_native_tp repeated Qwen MTP controls."""
import argparse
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
    result, records, settings = dict(arms={}, inputs=[]), {}, None
    for phase in ('baseline','candidate'):
        folder = getattr(args, phase)
        assert json.loads((folder/'passed.json').read_text())['passed']
        inputs = json.loads((folder/'inputs.json').read_text())
        path = folder/'generator-timings.json'
        data = path.read_bytes()
        records[phase] = json.loads(data)
        matched = {k:inputs['args'][k] for k in ('model','single','tp_devices','generator_bench_runs')}
        matched['cache_bits'] = inputs['args'].get('cache_bits')
        matched.update(config=inputs['config_sha256'], weights=inputs['weight_files'])
        matched['allocation_sha256'] = hashlib.sha256((folder/'allocation.json').read_bytes()).hexdigest()
        matched.update({k:inputs[k] for k in ('visible','cache_tokens','max_context')})
        matched['rank_devices'] = [(r['rank'],r['device'],r['device_uuid']) for r in records[phase][0]['evidence']]
        assert settings is None or settings == matched, 'Unmatched model/topology controls'
        settings = matched
        result['inputs'].append(dict(path=str(path), sha256=hashlib.sha256(data).hexdigest()))
        for native in (False,True):
            rows = [r for r in records[phase] if r['native']==native]
            assert len(rows) == matched['generator_bench_runs']
            def median(fn): return statistics.median(fn(r) for r in rows)
            def rounds(r):
                total = r['stats']['accepted_draft_tokens']+r['stats']['rejected_draft_tokens']
                assert r['draft_tokens'] > 0 and total % r['draft_tokens'] == 0
                return total // r['draft_tokens']
            result['arms'][phase+('-native' if native else '-stock')] = dict(
                samples=len(rows), decode_samples=[r['tokens_per_second'] for r in rows],
                decode_tps=median(lambda r:r['tokens_per_second']),
                wall_tps=median(lambda r:r['wall_tokens_per_second']),
                wall_s=median(lambda r:r['seconds']), prefill_s=median(lambda r:r['stats']['time_prefill']),
                accepted=median(lambda r:r['stats']['accepted_draft_tokens']),
                rejected=median(lambda r:r['stats']['rejected_draft_tokens']),
                verification_rounds=median(rounds),
                approximate_ms_per_round=median(lambda r:1000*r['stats']['time_generate']/rounds(r)),
                cumulative_peak_bytes=median(lambda r:sum(e['peak_allocated'] for e in r['evidence'])))
        signatures = [(r['completion'],r['stats']['accepted_draft_tokens'],r['stats']['rejected_draft_tokens']) for r in records[phase]]
        result[phase+'_within_release_equivalence'] = all(s==signatures[0] for s in signatures)
    pairs = [(a,b) for a in records['baseline'] for b in records['candidate']
             if (a['pair'],a['native'])==(b['pair'],b['native'])]
    result['cross_release_completions_equal'] = all(a['completion']==b['completion'] for a,b in pairs)
    result['settings'] = settings
    result['notes'] = ['Rates retain the existing new_tokens/time_generate convention.',
        'Fixed-draft proposal counts divided by draft length give verification rounds; trajectories can differ across releases.',
        'Memory peaks are cumulative within each validator process, including previous B1--4 correctness and warmup cases.']
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('settings','inputs')},indent=2))


if __name__ == '__main__':
    main()
