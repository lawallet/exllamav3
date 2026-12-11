"""Compare existing model-gate observations; never launch inference."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def ref(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def timing(path):
    rows = read(path)
    result = {}
    for enabled in (False, True):
        subset = [r for r in rows if r['native'] == enabled]
        if subset:
            result['native' if enabled else 'stock'] = dict(
                median=median(r['tokens_per_second'] for r in subset),
                samples=[r['tokens_per_second'] for r in subset],
                steps=sorted({r['steps'] for r in subset}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    comparisons = []
    for model in read(args.summary)['models']:
        current = Path(model['directory'])
        historical = args.history/current.name/current.name
        if not (historical/'inputs.json').exists():
            comparisons.append(dict(model=current.name, historical_available=False))
            continue
        a, b = read(historical/'inputs.json'), read(current/'inputs.json')
        keys = ('architecture', 'config_sha256', 'weight_files', 'visible',
                'max_context', 'cache_tokens', 'python', 'torch', 'cuda', 'triton', 'devices')
        match = {key:a.get(key) == b.get(key) for key in keys}
        excluded = {'output', 'extension_dir', 'triton_cache_root'}
        match['gate_arguments'] = {k:v for k,v in a['args'].items() if k not in excluded} == {
            k:v for k,v in b['args'].items() if k not in excluded}
        sources = [ref(historical/'inputs.json'), ref(current/'inputs.json')]
        for name in ('allocation.json', 'execution-layout.json'):
            if (historical/name).exists() and (current/name).exists():
                match[name] = read(historical/name) == read(current/name)
                sources += [ref(historical/name), ref(current/name)]
        row = dict(model=current.name, metadata_match=match, sources=sources)
        if (historical/'timings.json').exists() and (current/'timings.json').exists():
            old, new = timing(historical/'timings.json'), timing(current/'timings.json')
            row.update(historical=old, current=new, percent_change={
                mode:100*(new[mode]['median']/old[mode]['median']-1)
                for mode in old.keys() & new.keys()})
            sources += [ref(historical/'timings.json'), ref(current/'timings.json')]
        comparisons.append(row)
    report = dict(qualification=(
        'Incidental raw-decode gate samples, not speculative throughput. Metadata matches do not '
        'establish identical tuning or reducer environments; historical environment recording is '
        'incomplete. Different trajectories and short samples require qualification. MTP acceptance '
        'and timings are reported separately.'), comparisons=comparisons)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for row in comparisons:
        print(row['model'], 'metadata differences',
              [k for k,v in row.get('metadata_match', {}).items() if not v],
              'raw-decode percent change', row.get('percent_change'))


if __name__ == '__main__':
    main()
