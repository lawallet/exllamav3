"""Install the verified integration wheel without changing dependencies."""
import argparse
import ctypes
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions():
    return {d.metadata['Name'].lower().replace('_', '-'): d.version for d in distributions()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proof', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert Path(sys.executable).resolve() == Path('D:/tabbyAPI/venv/Scripts/python.exe')
    assert ctypes.CDLL('ucrtbase.dll')._setmaxstdio(4096) == 4096
    proof = json.loads(args.proof.read_text(encoding='utf-8-sig'))
    wheel = Path(proof['wheel'])
    assert sha(wheel) == proof['wheel_sha256']
    for name, expected in proof['source_hashes'].items():
        assert sha(ROOT/name) == expected, name
    assert sha(Path(proof['rollback'])) == proof['rollback_sha256']
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EXL3_', 'EXLLAMAV3_'))}
    env.update(CUDA_VISIBLE_DEVICES='2,1,0', EXL3_WDDM_MEMORY='1', EXL3_NATIVE_PLAN='1',
               EXL3_TP_REDUCE_THREADS='1', EXL3_NGRAM_STREAM='1', PYTHONPATH='',
               PYTHONDONTWRITEBYTECODE='1')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    before = versions()
    record = dict(wheel=str(wheel), wheel_sha256=proof['wheel_sha256'],
                  head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  environment={k:v for k,v in env.items() if k.startswith(
                      ('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_', 'PYTHON', 'TORCH_', 'OMP_', 'KMP_'))},
                  dependencies_before=before)
    (out/'inputs.json').write_text(json.dumps(record, indent=2))
    command = [sys.executable, '-I', '-m', 'pip', 'install', '--no-index', '--no-deps', '--force-reinstall', str(wheel)]
    with (out/'pip.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    after = versions()
    assert {k:v for k,v in before.items() if k != 'exllamav3'} == {
        k:v for k,v in after.items() if k != 'exllamav3'}, 'Dependency versions changed'
    assert after['exllamav3'] == proof['version']
    package = Path(sysconfig.get_path('purelib'))
    for name, expected in proof['source_hashes'].items():
        assert sha(package/name) == expected, name
    binary, = package.glob('exllamav3_ext*.pyd')
    assert sha(binary) == proof['extension_sha256']
    check = (
        'import ctypes,json,sys,torch,exllamav3,exllamav3_ext; '
        'from exllamav3.modules import native_plan; '
        'assert ctypes.CDLL("ucrtbase.dll")._setmaxstdio(4096)==4096; '
        'assert torch.__version__=="2.9.0+cu128" and torch.version.cuda=="12.8"; '
        'assert sys.version_info[:3]==(3,13,12) and native_plan.enabled; '
        'print(json.dumps(dict(package=exllamav3.__file__,extension=exllamav3_ext.__file__, '
        'python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,native_plan=native_plan.enabled)))'
    )
    imported = json.loads(subprocess.check_output([sys.executable, '-I', '-c', check],
        cwd=out, env=env, text=True, creationflags=subprocess.CREATE_NO_WINDOW))
    assert Path(imported['package']).parent == package/'exllamav3'
    assert Path(imported['extension']) == binary
    record.update(dependencies_after=after, installed=imported,
                  source_hashes=proof['source_hashes'], extension_sha256=sha(binary), passed=True)
    (out/'result.json').write_text(json.dumps(record, indent=2))
    print('Installed and verified', proof['version'], flush=True)


if __name__ == '__main__':
    main()
