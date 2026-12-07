"""Write matched release campaign manifests without running any GPU work."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'native-results/v1.7.0-integration'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['baseline', 'candidate'], required=True)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--version', required=True)
    p.add_argument('--glm-reduce-threads', type=int, choices=(0, 1), default=1,
                   help='GLM native TP reduction policy: 1 is the previously validated prefill setting; 0 retains the library default')
    a = p.parse_args()
    output = BASE/(a.phase+'-extra')
    package = str(a.package.resolve())
    original_hy4 = json.loads((ROOT/'native-results/hy4-native/installed-smoke-spec.json').read_text(encoding='utf-8-sig'))
    short = [case for case in original_hy4 if case.get('audit')]
    performance = [case for case in original_hy4 if not case.get('audit')]
    for offset in range(0, len(performance), 2):
        pair = performance[offset:offset+2]
        assert len(pair)==2 and not pair[0]['native'] and pair[1]['native']
        for repeat in (-1, 0, 1, 2):
            for case in pair if repeat%2==0 else pair[::-1]:
                stem, mode = case['name'].rsplit('-', 1)
                short.append(dict(case, name=stem+('-warm-' if repeat==-1 else f'-r{repeat}-')+mode,
                                  warm=repeat==-1, repeat=repeat))
    (BASE/'hy4-short-spec.json').write_text(json.dumps(short, indent=2))
    long_spec = BASE/'hy4-long-spec.json'
    long_cases = [case for case in json.loads(
        (ROOT/'native-results/hy4-native/installed-long-spec.json').read_text(encoding='utf-8-sig'))
        if not case.get('cuda_trace') and not case.get('profile')]
    for case in long_cases:
        case.setdefault('concurrency', 1)
    long_spec.write_text(json.dumps(long_cases, indent=2))
    jobs = []
    def add(name, script, args, env=None):
        jobs.append(dict(name=name, args=[str(ROOT/'util'/script), *map(str,args)],
                         env=env or {}))
    add('tp2-controls', 'validate_v170_runtime.py', ['--package', package, '--version', a.version,
        '--output', output/'tp2-controls', '--isolated-tuning', '--only', 'glm-bench', 'qwen-repeat'])
    dfly_long = BASE/'hy4-dfly-long-spec.json'
    dfly_long.write_text((ROOT/'native-results/hy4-tp/dfly-long-spec.json').read_text(encoding='utf-8-sig'),
                         encoding='utf-8')
    for label, spec, capacity, drafts in [('hy4-short', 'hy4-short-spec.json', 16384, 5),
                                         ('hy4-dfly-long', dfly_long.name, 32768, 5),
                                         ('hy4-long', 'hy4-long-spec.json', 134144, 0)]:
        add(label, 'hy4_native_research.py', ['run', '--package', package, '--output', output/label,
            '--spec', BASE/spec, '--native', '--drafts', drafts, '--capacity', capacity, '--telemetry'],
            {'EXLLAMAV3_TUNE_CACHE': str(output/(label+'-tune.bin')),
             'TRITON_CACHE_DIR': str(output/(label+'-triton'))})
    add('dense-prefill', 'benchmark_v170_prefill.py', ['--package', package,
        '--output', output/'dense-prefill'])
    (BASE/(a.phase+'-extra-queue.json')).write_text(json.dumps(jobs, indent=2))

    requests = []
    for context in ('short', '65k'):
        for dynamic in (False, True):
            label = context+('-dynamic' if dynamic else '-fixed3')
            for native in (False, True):
                requests.append(dict(name=label+('-native' if native else '-stock')+'-warm',
                    native=native, drafts=5 if dynamic else 3, dynamic=dynamic, context=context,
                    tokens=128, warm=True, freeze_calibration=native))
            for repeat in range(3 if context=='short' else 1):
                for native in (False, True):
                    requests.append(dict(name=label+f'-r{repeat}'+('-native' if native else '-stock'),
                        native=native, drafts=5 if dynamic else 3, dynamic=dynamic, context=context,
                        tokens=512))
    (BASE/'mtp-requests.json').write_text(json.dumps(requests, indent=2))
    more = []
    for case, topology in [('glm-tp', [0,1]), ('glm-tp', [0,1,2]), ('ds41', None)]:
        name = case+('-'+str(len(topology)) if topology else '')
        if case == 'glm-tp' and a.glm_reduce_threads == 1:
            name += '-reduce1'
        args = [str(ROOT/'util/benchmark_v170_mtp.py'), '--package', package, '--version', a.version,
                '--case', case, '--spec', str(BASE/'mtp-requests.json'), '--output', str(output/name)]
        if topology:
            args += ['--tp-devices', *map(str,topology)]
        more.append(dict(name=name,args=args,env=dict(EXL3_NATIVE_PLAN='1',EXL3_NATIVE_QWEN_BLOCK='0',
            EXL3_NATIVE_GLM_BLOCK='0',EXL3_NATIVE_DSV41_PROJECTIONS='1',
            EXLLAMAV3_TUNE_CACHE=str(output/(name+'-tune.bin')),TRITON_CACHE_DIR=str(output/(name+'-triton')))))
        if case == 'glm-tp':
            more[-1]['env']['EXL3_TP_REDUCE_THREADS'] = str(a.glm_reduce_threads)
    (BASE/(a.phase+'-mtp-queue.json')).write_text(json.dumps(more, indent=2))
    offload_spec = BASE/'mtp-offload-requests.json'
    offload_spec.write_text(json.dumps([s for s in requests if s['context']=='short'], indent=2))
    offload = dict(more[-1])
    offload['name'] = 'ds41-cpu-split32'
    offload['args'] = list(offload['args'])
    offload['args'][offload['args'].index('--spec')+1] = str(offload_spec)
    offload['args'][offload['args'].index('--output')+1] = str(output/offload['name'])
    offload['args'] += ['--moe-cpu-split', '32']
    offload['env'] = dict(offload['env'],
        EXL3_MOE_CPU_SWAP='0',
        EXLLAMAV3_TUNE_CACHE=str(output/(offload['name']+'-tune.bin')),
        TRITON_CACHE_DIR=str(output/(offload['name']+'-triton')))
    (BASE/(a.phase+'-offload-queue.json')).write_text(json.dumps([offload], indent=2))
    qwen_spec = BASE/'qwen-mtp-requests.json'
    qwen_spec.write_text(json.dumps([dict(s, drafts=4, name=s['name'].replace('fixed3', 'fixed4'))
                                    for s in requests if not s['dynamic']], indent=2))
    qwen_jobs = []
    for case in ('qwen', 'qwen-tp'):
        args = [str(ROOT/'util/benchmark_v170_mtp.py'), '--package', package, '--version', a.version,
                '--case', case, '--spec', str(qwen_spec), '--output', str(output/case)]
        if case.endswith('-tp'):
            args += ['--tp-devices', '0', '1']
        qwen_jobs.append(dict(name=case, args=args, env=dict(EXL3_NATIVE_PLAN='1',
            EXL3_NATIVE_QWEN_BLOCK='0', EXL3_NATIVE_GLM_BLOCK='0',
            EXLLAMAV3_TUNE_CACHE=str(output/(case+'-tune.bin')), TRITON_CACHE_DIR=str(output/(case+'-triton')))))
    (BASE/(a.phase+'-qwen-queue.json')).write_text(json.dumps(qwen_jobs, indent=2))
    hy4 = json.loads((BASE/'hy4-short-spec.json').read_text())[0]
    tp_cases = []
    for batch, context in ((1, 0), (3, 0), (3, 8192), (3, 65536)):
        for repeat in (-1, 0, 1) if context==0 else (-1, 0):
            for native in (False, True) if repeat%2==0 else (True, False):
                tp_cases.append(dict(hy4, name=f'b{batch}-c{context}-r{repeat}'+('-native' if native else '-stock'),
                    native=native, audit=False, concurrency=batch, context=context,
                    drafts=0, tokens=64 if repeat==-1 else 512))
    (BASE/'hy4-tp-spec.json').write_text(json.dumps(tp_cases, indent=2))
    (BASE/(a.phase+'-hy4-tp-queue.json')).write_text(json.dumps([dict(name='hy4-tp-controls',args=[
        str(ROOT/'util/validate_v170_runtime.py'), '--package', package, '--version', a.version,
        '--output', str(output/'hy4-tp-controls'), '--isolated-tuning', '--only',
        'hy4-bench-tp2', 'hy4-bench-tp3'])], indent=2))
    print(BASE/(a.phase+'-extra-queue.json'))


if __name__ == '__main__':
    main()
