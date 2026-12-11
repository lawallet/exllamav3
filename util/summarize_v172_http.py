"""Audit saved installed-wheel HTTP evidence without issuing requests."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def counters(status):
    if 'tp' in status:
        return {f"{rank['rank']}:{block['key']}": block['executions']
                for rank in status['tp'] for block in rank['blocks']}
    return {key: sum(plan['replays'] for plan in plans)
            for key, plans in status['native'].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--installed-proof', type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    proof = read(args.installed_proof)
    result = read(directory/'result.json')
    assert proof['passed'] and result['passed']
    assert result['server_exitcode'] == 0 and not result.get('forced_shutdown')
    assert result['config_hashes_before'] == result['config_hashes_after']
    assert result['synchronized_concurrent_start']
    assert all(pair['tokens_exact'] for pair in result['pairs'])
    for key, value in dict(CUDA_VISIBLE_DEVICES='2,1,0', EXL3_NATIVE_PLAN='1',
            EXL3_WDDM_MEMORY='1', EXL3_NGRAM_STREAM='1', EXL3_TP_REDUCE_THREADS='1').items():
        assert result['environment'][key] == value
    rows, sources = [], []
    previous = result['status_before']
    for label in ('warm', 'ordinary', 'batch2', 'batch3', 'long', 'stream'):
        paired = []
        for mode in ('stock', 'native'):
            source = directory/(label+'-'+mode+'.json')
            record = read(source)
            status = record['diagnostics']['status']
            assert status['extension_sha256'] == proof['extension_sha256']
            assert status['version'] == proof['dependencies_after']['exllamav3']
            assert Path(status['package']) == Path(proof['installed']['package'])
            assert Path(status['extension']) == Path(proof['installed']['extension'])
            assert status['visible'] == '2,1,0'
            assert len(status['ngrams']) == 4
            assert all(g['mode'] == 'trellis_disk' for g in status['ngrams'])
            before = counters(record.get('control', previous))
            after = counters(status)
            deltas = {key: after.get(key, 0)-before.get(key, 0)
                      for key in before.keys() | after.keys()}
            if mode == 'native':
                ranks = len(status['tp']) if 'tp' in status else 1
                assert len(after) == 42*ranks
                assert all(delta > 0 for delta in deltas.values())
            else:
                assert all(delta == 0 for delta in deltas.values())
            jobs = sorted(record['diagnostics']['state']['jobs'], key=lambda j: j['ids'][0])
            paired.append(jobs)
            rows.append(dict(name=record['name'], requests=len(jobs),
                generated_tokens=sum(j['new_tokens'] for j in jobs),
                prompt_tokens=[j['prompt_tokens'] for j in jobs],
                accepted=sum(j['accepted'] for j in jobs),
                rejected=sum(j['rejected'] for j in jobs),
                aggregate_decode_tps=sum(j['new_tokens']-1 for j in jobs)/max(j['time_generate'] for j in jobs),
                active_blocks=sum(delta > 0 for delta in deltas.values()),
                counter_kind='block executions' if 'tp' in status else 'graph replays',
                counter_delta_values=sorted(set(deltas.values()))))
            sources.append(dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
            previous = status
        assert [j['ids'] for j in paired[0]] == [j['ids'] for j in paired[1]]
    sources.extend(dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
                   for source in (directory/'result.json', args.installed_proof))
    summary = dict(passed=True, extension_sha256=proof['extension_sha256'],
        requests=sum(row['requests'] for row in rows),
        generated_tokens=sum(row['generated_tokens'] for row in rows),
        rows=rows, sources=sources, pairs=result['pairs'],
        persistent_configs_unchanged=True, normal_shutdown=True,
        qualification='Actual API correctness gates with explicit scheduling and native activity; incidental timings are not isolated performance benchmarks.')
    assert summary['requests'] == 18 and summary['generated_tokens'] == 4224
    (directory/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in summary.items() if key not in ('sources', 'pairs')}, indent=2))


if __name__ == '__main__':
    main()
