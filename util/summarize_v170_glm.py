"""Summarize matched profile_final_ir release controls and acceptance work."""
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
    groups, inputs, samples, allocations = defaultdict(dict), [], {}, {}
    settings = None
    for phase in ('baseline', 'candidate'):
        folder = getattr(args, phase)
        provenance = json.loads((folder/'inputs.json').read_text())
        allocations[phase] = json.loads((folder/'allocation.json').read_text())
        config = provenance['args']
        matched = {k:config[k] for k in ('model','lengths','runs','modes','mtp','single','tp_devices','batch','warm_longest')}
        for key in ('visible','cache_tokens','architecture','devices','torch','cuda','triton','model_config','weights'):
            matched[key+'_sha256'] = hashlib.sha256(json.dumps(provenance[key],sort_keys=True).encode()).hexdigest()
        matched['prompt_sha256'] = hashlib.sha256((folder/'prompt.json').read_bytes()).hexdigest()
        assert settings is None or settings == matched, 'Unmatched benchmark settings'
        settings = matched
        data = (folder/'results.json').read_bytes()
        inputs.append(dict(path=str(folder/'results.json'), sha256=hashlib.sha256(data).hexdigest()))
        samples[phase] = json.loads(data)
        assert len(samples[phase]) == len(config['lengths'])*len(config['modes'])*config['runs']
        for row in samples[phase]:
            assert not row['instrumented']
            assert len(row['stats']) == 1, 'This summary is for single-request controls'
            groups[row['length']].setdefault(phase+'-'+row['mode'], []).append(row)
    summary = []
    for length, arms in groups.items():
        result = dict(tokens=length, arms={})
        for arm, rows in arms.items():
            def median(fn):
                return statistics.median(fn(r) for r in rows)
            def rounds(row):
                s = row['stats'][0]
                total = s['accepted_draft_tokens']+s['rejected_draft_tokens']
                assert row['draft_tokens'] > 0 and total % row['draft_tokens'] == 0
                return total // row['draft_tokens']
            result['arms'][arm] = dict(samples=len(rows),
                decode_tps=median(lambda r:r['decode_tps']), wall_tps=median(lambda r:r['wall_tps']),
                wall_s=median(lambda r:r['seconds']), prefill_s=median(lambda r:r['stats'][0]['time_prefill']),
                accepted=median(lambda r:r['stats'][0]['accepted_draft_tokens']),
                rejected=median(lambda r:r['stats'][0]['rejected_draft_tokens']),
                verification_rounds=median(rounds),
                approximate_ms_per_round=median(lambda r:1000*r['stats'][0]['time_generate']/rounds(r)),
                allocated_bytes=median(lambda r:sum(m['after']['allocated'] for m in r['rank_memory'])),
                reserved_bytes=median(lambda r:sum(m['after']['reserved'] for m in r['rank_memory'])))
        result['within_release_equivalence'] = {}
        for phase in ('baseline','candidate'):
            rows = [r for r in samples[phase] if r['length']==length]
            signatures = [(r['completion_hashes'], [(s['accepted_draft_tokens'],s['rejected_draft_tokens']) for s in r['stats']]) for r in rows]
            result['within_release_equivalence'][phase] = all(s==signatures[0] for s in signatures)
        pairs = [(a,b) for a in samples['baseline'] for b in samples['candidate']
                 if a['length']==b['length']==length and (a['pair'],a['mode'])==(b['pair'],b['mode'])]
        result['cross_release_completion_hashes_equal'] = all(a['completion_hashes']==b['completion_hashes'] for a,b in pairs)
        summary.append(result)
    args.output.write_text(json.dumps(dict(settings=settings, summary=summary, inputs=inputs,
        allocation_identical=allocations['baseline']==allocations['candidate'],
        allocation_sha256={phase:hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest() for phase,plan in allocations.items()},
        notes=['Rates retain the existing driver convention new_tokens/time_generate.',
               'Any unequal allocation plans qualify the cross-release comparison; requested topology alone does not prove identical placement.',
               'Fixed-draft proposal counts divided by draft length give verification rounds; normalized timings retain changed trajectories.',
               'Per-rank allocations include resident native plans during stock arms; these are endpoint, not peak counters.']), indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
