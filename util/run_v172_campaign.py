"""Run a recorded release validation queue serially, stopping on first failure."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def gpu_snapshot():
    return subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,temperature.gpu,pstate,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,memory.free',
        '--format=csv'], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='+', help='Run selected named jobs from the recorded manifest')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = json.loads(args.spec.read_text(encoding='utf-8-sig'))
    if args.only:
        assert set(args.only) <= {job['name'] for job in jobs}, args.only
        jobs = [job for job in jobs if job['name'] in args.only]
    (args.output/'spec.json').write_text(json.dumps(jobs, indent=2), encoding='utf-8')
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}
    env.update(CUDA_VISIBLE_DEVICES='2,1,0', EXL3_NGRAM_STREAM='1', EXL3_WDDM_MEMORY='1', EXL3_NATIVE_PLAN='1', EXL3_TP_REDUCE_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='')
    results = []
    for job in jobs:
        name = job['name']
        assert name and all(c.isalnum() or c in '-_' for c in name)
        command = [sys.executable, '-I', *job['args']]
        job_env = dict(env, **job.get('env', {}))
        assert job_env['CUDA_VISIBLE_DEVICES'] == '2,1,0'
        row = dict(name=name, command=command, environment={k:v for k,v in job_env.items() if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_', 'OMP_', 'KMP_', 'PYTHON', 'TORCH_'))},
                   started=time.time(), status='running', gpu_before=gpu_snapshot())
        results.append(row)
        def save():
            (args.output/'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        save()
        print('START', name, flush=True)
        with (args.output/(name+'.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=job_env, stdout=log,
                                    stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        row.update(returncode=result.returncode, finished=time.time(), status='finished', gpu_after=gpu_snapshot())
        expected_oom = (result.returncode != 0 and job.get('allow_cuda_oom', False)
                        and 'torch.OutOfMemoryError: CUDA out of memory' in
                        (args.output/(name+'.log')).read_text(encoding='utf-8'))
        if expected_oom:
            row['capacity_failure'] = 'CUDA out of memory; this is not a correctness pass'
        save()
        print('END', name, result.returncode, flush=True)
        if result.returncode and not expected_oom:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
