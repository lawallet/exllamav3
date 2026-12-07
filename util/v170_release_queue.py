"""Assemble the serial engine campaign; installation and HTTP remain separate."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'native-results/v1.7.0-integration'
SUFFIX = '+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.2'
PACKAGES = {'baseline': BASE/'premerge/baseline',
            'candidate': BASE/'package/build/lib.win-amd64-cpython-313'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=PACKAGES['candidate'])
    args = parser.parse_args()
    PACKAGES['candidate'] = args.candidate.resolve()
    jobs = []
    for name in ('hy4-short', 'hy4-dfly-long', 'hy4-long', 'dense-prefill', 'tp2-controls'):
        for phase in ('baseline', 'candidate'):
            source = json.loads((BASE/(phase+'-extra-queue.json')).read_text())
            job = next(j for j in source if j['name'] == name)
            jobs.append(dict(job, name=phase+'-'+name))
            if name.startswith('hy4-'):
                pairs = {'hy4-short':20, 'hy4-dfly-long':2, 'hy4-long':3}[name]
                jobs.append(dict(name=phase+'-'+name+'-verify', args=[
                    str(ROOT/'util/verify_hy4_engine_pairs.py'), str(BASE/(phase+'-extra')/name),
                    '--spec', str(BASE/(name+'-spec.json')), '--pairs', str(pairs)]))
    jobs.append(dict(name='candidate-original-controls', args=[
        str(ROOT/'util/validate_hy4_shared.py'), '--package', str(PACKAGES['candidate']),
        '--version', '1.7.0'+SUFFIX, '--output', str(BASE/'candidate-original-controls'),
        '--isolated-tuning', '--only', 'glm-bench', 'qwen-repeat', 'nemotron-validate', 'nemotron-bench']))
    matrix = ['glm-layer', 'glm-two', 'glm-three', 'qwen-single', 'qwen-two', 'qwen-three',
              'deepseek-two', 'deepseek-three', 'gemma-single', 'gemma-two', 'gemma-three',
              'devstral-single', 'devstral-two', 'devstral-three', 'qwen-two-cacheq8',
              'devstral-single-cacheq4', 'hy4-lifecycle-tp2', 'hy4-lifecycle-tp3',
              'hy4-oracles-tp2', 'hy4-oracles-tp3']
    for name in matrix:
        jobs.append(dict(name='candidate-'+name, args=[
            str(ROOT/'util/validate_v170_runtime.py'), '--package', str(PACKAGES['candidate']),
            '--version', '1.7.0'+SUFFIX, '--output', str(BASE/'candidate-models'/name),
            '--isolated-tuning', '--only', name]))
    for group in ('mtp', 'qwen', 'offload', 'hy4-tp'):
        sources = {phase:json.loads((BASE/(phase+'-'+group+'-queue.json')).read_text())
                   for phase in ('baseline', 'candidate')}
        assert [j['name'] for j in sources['baseline']] == [j['name'] for j in sources['candidate']]
        for index in range(len(sources['baseline'])):
            for phase in ('baseline', 'candidate'):
                job = sources[phase][index]
                jobs.append(dict(job, name=phase+'-'+group+'-'+job['name']))
    destination = BASE/'engine-campaign.json'
    destination.write_text(json.dumps(jobs, indent=2), encoding='utf-8')
    print(destination, len(jobs), 'serial jobs')


if __name__ == '__main__':
    main()
