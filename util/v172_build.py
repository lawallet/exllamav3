"""Build the release candidate and retain exact source/extension provenance."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = (ROOT/Path(sys.argv[sys.argv.index('--build-base') + 1]).parent).resolve()
assert OUT.is_relative_to(ROOT/'native-results/v1.7.2-integration')
sys.path.insert(0, str(ROOT))
from util.v166_test_progress import pytest_configure
pytest_configure(None)

def hashes():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'exllamav3').rglob('*')
            if p.is_file() and p.suffix in ('.py', '.cpp', '.cu', '.h', '.cuh')}

if __name__ == '__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,1,0'
    before = hashes()
    proof = dict(source_hashes=before, command=sys.argv, started=time.time(),
                 environment={k:v for k,v in os.environ.items()
                     if k.startswith(('EXL3_', 'EXLLAMAV3_', 'CUDA_', 'TRITON_',
                                      'OMP_', 'KMP_', 'PYTHON', 'TORCH_', 'EXLLAMA_'))
                     or k in ('CC', 'CXX', 'CL', 'MAX_JOBS', 'DISTUTILS_USE_SDK', 'VCINSTALLDIR')},
                 head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                 version=runpy.run_path(str(ROOT/'exllamav3/version.py'))['__version__'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'build-inputs.json').write_text(json.dumps(proof, indent=2))
    sys.argv = ['setup.py', *sys.argv[1:]]
    runpy.run_path(str(ROOT/'setup.py'), run_name='__main__')
    assert before == hashes(), 'Build sources changed during compilation'
    binary, = (OUT/'build').glob('lib.*/exllamav3_ext*.pyd')
    proof.update(finished=time.time(), extension=str(binary),
                 extension_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    (OUT/'build-proof.json').write_text(json.dumps(proof, indent=2))

