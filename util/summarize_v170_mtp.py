"""Compare complete, matched release MTP runs without pooling stock and native."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parents[1]/'native-results/v1.7.0-integration'


def describe(values):
    return dict(n=len(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['glm-tp-2', 'glm-tp-3', 'glm-tp-2-reduce1', 'glm-tp-3-reduce1', 'ds41',
                                       'qwen', 'qwen-tp', 'ds41-cpu-split32'])
    args = parser.parse_args()
    groups, records, inputs = defaultdict(lambda: defaultdict(list)), {}, []
    specs = matched_environment = matched_placement = matched_prompts = matched_driver = None
    for phase in ('baseline', 'candidate'):
        folder = BASE/(phase+'-extra')/args.case
        assert json.loads((folder/'complete.json').read_text())['success']
        driver = hashlib.sha256((folder/'benchmark-source.py').read_bytes()).hexdigest()
        assert matched_driver is None or matched_driver == driver, 'Unmatched benchmark driver'
        matched_driver = driver
        environment = json.loads((folder/'environment.json').read_text())
        selected = {k:environment[k] for k in ('model','config_sha256','capacity','history','chunk','budgets','tp_budgets','tp_devices','cuda_devices','torch','environment')}
        assert matched_environment is None or matched_environment == selected, 'Unmatched execution settings'
        matched_environment = selected
        loaded = json.loads((folder/'loaded.json').read_text())
        placement = {k:loaded[k] for k in ('placement','tp_plan','target_output_device','tp_output_device','ngrams','cpu_expert_offload','capacity','history')}
        assert matched_placement is None or matched_placement == placement, 'Unmatched model placement'
        matched_placement = placement
        prompts = json.loads((folder/'prompts.json').read_text())
        assert matched_prompts is None or matched_prompts == prompts, 'Unmatched prompt tokens'
        matched_prompts = prompts
        current = json.loads((folder/'requests.json').read_text())
        assert specs is None or specs == current, 'Unmatched request specifications'
        specs = current
        records[phase] = {}
        for setting in current:
            path = folder/(setting['name']+'.json')
            data = path.read_bytes()
            row = json.loads(data)
            assert row['settings'] == setting
            inputs.append(dict(path=str(path), sha256=hashlib.sha256(data).hexdigest()))
            records[phase][row['name']] = row
            if row['warm']:
                continue
            key = (setting['context'], setting['drafts'], setting['dynamic'])
            groups[key][phase+('-native' if setting['native'] else '-stock')].append(row)
    summaries = []
    for key, arms in groups.items():
        summary = dict(context=key[0], drafts=key[1], dynamic=key[2], arms={})
        for arm, rows in arms.items():
            def metric(fn):
                return describe([fn(row) for row in rows])
            accepted = sum(row['accepted'] for row in rows)
            rejected = sum(row['rejected'] for row in rows)
            iterations = sum(row['decode_iterations'] for row in rows)
            summary['arms'][arm] = dict(
                decode_tps=metric(lambda r: (r['job']['new_tokens']-1)/r['job']['time_generate']),
                end_to_end_tps=metric(lambda r: r['job']['new_tokens']/r['wall_s']),
                wall_s=metric(lambda r: r['wall_s']),
                prefill_s=metric(lambda r: r['job']['time_prefill']),
                prefill_tps=metric(lambda r: (r['job']['prompt_tokens']-r['job']['cached_tokens'])/r['job']['time_prefill']),
                backend_ttft_s=metric(lambda r: r['backend_timestamps']['first_token']-r['backend_timestamps']['first_prefill']),
                parent_cpu_s=metric(lambda r: r['cpu_s']),
                tree_cpu_s=metric(lambda r: r['cpu_tree']['core_equivalents']*r['wall_s']),
                allocated_bytes=metric(lambda r: sum(m['allocated'] for m in (r['rank_memory_after'] or r['memory']))),
                request_peak_bytes=metric(lambda r: sum(m['peak'] for m in (r['rank_memory_after'] or r['memory']))),
                accepted=accepted, rejected=rejected,
                acceptance=accepted/(accepted+rejected) if accepted+rejected else None,
                accepted_per_iteration=accepted/iterations,
                mean_tokens_advanced=sum(r['mean_tokens_advanced']*r['decode_iterations'] for r in rows)/iterations,
                decode_iterations=metric(lambda r:r['decode_iterations']),
                approximate_ms_per_iteration=metric(lambda r:1000*r['job']['time_generate']/r['decode_iterations']),
                same_configuration_exact=all(r['same_configuration_exact'] for r in rows),
                sources=[r['name'] for r in rows])
        summary['cross_release_equivalence'] = {
            field: all(records['baseline'][s['name']][field] == records['candidate'][s['name']][field]
                       for s in specs if not s.get('warm') and
                       (s['context'],s['drafts'],s['dynamic']) == key)
            for field in ('ids','accepted','rejected','draft_stats','calibration_before')}
        summaries.append(summary)
    result = dict(case=args.case, benchmark_sha256=matched_driver, summary=summaries, inputs=inputs, notes=[
        'Warmups excluded; three short and one long measured samples per arm.',
        'Decode uses (new_tokens-1)/time_generate; backend TTFT starts at first prefill, excluding queue wait.',
        'CPU time includes prefill; tree CPU includes expert workers. Peak counters reset per request, while graphs can remain resident in stock arms.',
        'TP rank memory includes the parent/output rank and its draft; adding parent memory again would double-count it. Summed per-rank allocator peaks need not occur simultaneously and are not an NVML device-memory peak.',
        'Iteration-normalized timings still depend on trajectory and verification-window distribution.',
        'Cross-release trajectory/calibration differences prevent attributing all throughput changes to execution speed.'])
    destination = BASE/(args.case+'-comparison.json')
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
