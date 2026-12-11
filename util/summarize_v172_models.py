"""Summarize saved model evidence without running inference or changing its results."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def reference(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def model_result(path):
    inputs = read(path/'inputs.json')
    result = dict(directory=str(path), passed=read(path/'passed.json')['passed'],
                  architecture=inputs['architecture'], model=inputs['model'],
                  args=inputs['args'], visibility=inputs['visible'],
                  config_sha256=inputs['config_sha256'],
                  extension_sha256=inputs['extension_sha256'], sources=[])
    correctness = path/'correctness.json'
    if correctness.exists():
        cases = read(correctness)
        result['correctness'] = [
            {key:value for key,value in case.items() if key not in ('reference','native','single')}
            for case in cases]
        result['sources'].append(reference(correctness))
        counters = Counter()
        for case in cases:
            native = case.get('native', case.get('single', {}))
            counters.update(native.get('single_counts') or {})
            for rank in native.get('evidence', []):
                counters['rank_observations'] += 1
                counters['shadow_checks'] += rank.get('shadow_checks', 0)
                for block in rank.get('blocks', []):
                    for key in ('executions','builds','graph_captures','graph_replays'):
                        counters[key] += block.get(key, 0)
        # These are sums of cumulative observations, not unique execution totals.
        result['native_counter_observation_sums'] = dict(counters)
    generators = []
    for file in sorted(path.glob('generator-*-*.json')):
        value = read(file)
        if not isinstance(value, dict) or 'reference' not in value:
            continue
        record = dict(file=file.name, exact=value['exact'],
                      reference_native=value.get('reference_native', False),
                      native_fallback_only=value['native']['fallback_only'])
        for mode in ('reference', 'native'):
            rows = [row for run in value[mode]['summaries'] for row in run]
            totals = {key:sum(row.get(key, 0) or 0 for row in rows)
                      for key in ('new_tokens', 'accepted_draft_tokens', 'rejected_draft_tokens')}
            attempts = totals['accepted_draft_tokens'] + totals['rejected_draft_tokens']
            totals['acceptance'] = totals['accepted_draft_tokens']/attempts if attempts else None
            record[mode] = totals
        generators.append(record)
        result['sources'].append(reference(file))
    result['generator_cases'] = generators
    timings = path/'timings.json'
    if timings.exists():
        rows = read(timings)
        result['incidental_decode'] = {}
        for enabled in (False, True):
            subset = [row for row in rows if row['native'] == enabled]
            if subset:
                result['incidental_decode']['native' if enabled else 'stock'] = dict(
                    samples=[row['tokens_per_second'] for row in subset],
                    median=median(row['tokens_per_second'] for row in subset),
                    steps=sorted({row['steps'] for row in subset}))
        result['sources'].append(reference(timings))
    generator_timings = path/'generator-timings.json'
    if generator_timings.exists():
        result['incidental_mtp'] = [
            {key:value for key,value in row.items() if key not in ('completion','evidence')}
            for row in read(generator_timings)]
        result['sources'].append(reference(generator_timings))
    result['sources'] += [reference(path/name) for name in ('inputs.json','passed.json')]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gates', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extension-sha256', help='Include only gates for this compiled payload')
    args = parser.parse_args()
    models, diagnostics = [], []
    for directory in sorted(args.gates.iterdir()):
        if not directory.is_dir():
            continue
        for passed in sorted(directory.glob('*/passed.json')):
            path = passed.parent
            if (path/'inputs.json').exists() and 'architecture' in read(path/'inputs.json'):
                if args.extension_sha256 and read(path/'inputs.json')['extension_sha256'] != args.extension_sha256:
                    continue
                record = model_result(path)
                # Diagnostic directories are explicit in the recorded campaign;
                # never count a feature-disabled control as a release gate.
                diagnostic_input = directory/'inputs.json'
                diagnostic = 'diagnostic' in directory.name
                if diagnostic_input.exists():
                    diagnostic |= 'diagnostic' in read(diagnostic_input).get('purpose', '').lower()
                    record['sources'].append(reference(diagnostic_input))
                record['diagnostic'] = diagnostic
                (diagnostics if diagnostic else models).append(record)
    args.output.write_text(json.dumps(dict(extension_sha256=args.extension_sha256,
        models=models, diagnostics=diagnostics), indent=2), encoding='utf-8')
    print('Summarized', len(models), 'completed model gates and', len(diagnostics), 'diagnostics')


if __name__ == '__main__':
    main()
