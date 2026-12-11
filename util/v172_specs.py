"""Record bounded existing correctness gates, without the historical benchmark matrix."""
import argparse
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'native-results/v1.7.2-integration'
HISTORY = ROOT/'native-results/v1.7.0-integration'

def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()
    version = runpy.run_path(str(ROOT/'exllamav3/version.py'))['__version__']
    jobs = []
    def add(name, script, arguments, env=None):
        settings = dict(EXLLAMAV3_TUNE_CACHE=str(BASE/'tuning.bin'),
                        TRITON_CACHE_DIR=str(BASE/'triton'))
        settings.update(env or {})
        jobs.append(dict(name=name, args=[str(ROOT/'util'/script), *map(str,arguments)], env=settings))
    def gate(name):
        add(name, 'validate_v172_runtime.py', ['--package',package,'--version',version,
            '--output',BASE/'gates'/name,'--only',name])
    for name in ('v172-contracts', 'suite', 'slow-suite', 'cpu-flags', 'qwen-cancel',
                 'mgemm-0', 'mgemm-1', 'mgemm-2', 'ds41-sites-eager', 'ds41-sites-graphs'):
        gate(name)
    save(BASE/'suite-queue.json', jobs)
    jobs.clear()
    for name in ('glm-layer','glm-two','glm-three','qwen-single','qwen-two','qwen-three',
                 'deepseek-two','deepseek-three','gemma-single','gemma-two','gemma-three',
                 'devstral-single','devstral-two','devstral-three','qwen-two-cacheq8',
                 'devstral-single-cacheq4','nemotron-validate',
                 'hy4-lifecycle-tp2','hy4-lifecycle-tp3','hy4-oracles-tp2','hy4-oracles-tp3'):
        gate(name)
    for label, source, pairs, capacity, drafts in (
        ('hy4-short', ROOT/'native-results/hy4-native/installed-smoke-spec.json',8,16384,5),
        ('hy4-long', HISTORY/'hy4-long-spec.json',3,134144,0),
        ('hy4-dfly-long', HISTORY/'hy4-dfly-long-spec.json',2,32768,5),
    ):
        spec = BASE/(label+'-spec.json')
        save(spec, json.loads(source.read_text(encoding='utf-8-sig')))
        add(label,'hy4_native_research.py',['run','--package',package,'--output',BASE/'gates'/label,
            '--spec',spec,'--native','--drafts',drafts,'--capacity',capacity])
        add(label+'-verify','verify_hy4_engine_pairs.py',[BASE/'gates'/label,'--spec',spec,'--pairs',pairs])
    for case in ('glm-tp','qwen-tp','ds41'):
        spec = BASE/(case+'-requests.json')
        requests=[]
        for context in (('short',) if case=='ds41' else ('short','65k')):
            for dynamic in ((False,) if case=='qwen-tp' else (False,True)):
                for native in (False,True):
                    requests.append(dict(name=context+('-dynamic' if dynamic else '-fixed')+('-native' if native else '-stock'),
                        native=native,drafts=4 if case=='qwen-tp' else 5 if dynamic else 3,
                        dynamic=dynamic,context=context,tokens=64 if case=='ds41' else 128))
        save(spec,requests)
        extra = ['--capacity',4096,'--chunk-size',256] if case=='ds41' else ['--tp-devices',0,1]
        add(case+'-mtp','benchmark_v170_mtp.py',['--package',package,'--version',version,
            '--case',case,'--spec',spec,'--output',BASE/'gates'/(case+'-mtp'),*extra],
            dict(EXL3_NATIVE_DSV41_PROJECTIONS='1'))
    save(BASE/'model-queue.json',jobs)
    model_jobs = len(jobs)
    jobs.clear()
    add('install', 'install_v172.py', ['--proof', BASE/'wheel-candidate/proof.json',
        '--output', BASE/'installation'])
    for ranks in (None, 2, 3):
        name = 'http-single' if ranks is None else 'http-tp'+str(ranks)
        extra = [] if ranks is None else ['--tp-ranks', ranks]
        add(name, 'validate_v172_http.py', ['--version', version, '--output', BASE/name,
            '--synchronize-concurrent-start', *extra])
    add('http-nemotron-mtp', 'validate_v172_nemotron_http.py', ['--version', version,
        '--output', BASE/'http-nemotron-mtp'])
    save(BASE/'http-queue.json', jobs)
    print('Prepared suite queue,', model_jobs, 'model/oracle jobs, and installation/HTTP queue.')

if __name__=='__main__':
    main()
