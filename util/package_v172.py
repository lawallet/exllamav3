"""Package the validated build, verify every payload, and preserve its rollback wheel."""
import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--build-proof', type=Path,
                   default=ROOT/'native-results/v1.7.2-integration/package/build-proof.json')
    a = p.parse_args()
    candidate, output = a.candidate.resolve(), a.output.resolve()
    build_proof = json.loads(a.build_proof.read_text())
    old_proof = json.loads((ROOT/'native-results/v1.7.0-integration/wheel-candidate-r2/proof.json').read_text())
    binary, = candidate.glob('exllamav3_ext*.pyd')
    assert digest(binary) == build_proof['extension_sha256']
    for name, expected in build_proof['source_hashes'].items():
        assert digest(ROOT/name) == digest(candidate/name) == expected, name
    version = runpy.run_path(str(candidate/'exllamav3/version.py'))['__version__']
    assert version == build_proof['version'] and version.startswith('1.7.2+')
    rollback = Path(old_proof['wheel'])
    assert digest(rollback) == old_proof['wheel_sha256']
    output.mkdir(parents=True, exist_ok=False)
    (output/'rollback').mkdir()
    shutil.copy2(rollback, output/'rollback'/rollback.name)
    build = output/'build'
    library = build/'lib.win-amd64-cpython-313'
    shutil.copytree(candidate, library, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    sys.path.insert(0, str(ROOT/'util'))
    from v166_test_progress import pytest_configure
    pytest_configure(None)
    import setuptools
    original = setuptools.setup
    def setup(**kwargs):
        kwargs.setdefault('options', {}).setdefault('build', {})['build_base'] = str(build)
        return original(**kwargs)
    setuptools.setup = setup
    sys.path.insert(0, str(ROOT))
    sys.argv = ['setup.py', 'bdist_wheel', '--skip-build', '--dist-dir', str(output/'wheels'),
                '--bdist-dir', str(output/'wheel-stage')]
    runpy.run_path(str(ROOT/'setup.py'), run_name='__main__')
    wheel, = (output/'wheels').glob('*.whl')
    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read(binary.name)).hexdigest() == build_proof['extension_sha256']
        actual = {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()
                  if name.startswith('exllamav3/') and Path(name).suffix in ('.py','.cpp','.cu','.h','.cuh')}
        assert actual == build_proof['source_hashes']
        meta, = [name for name in z.namelist() if name.endswith('.dist-info/METADATA')]
        assert BytesParser().parsebytes(z.read(meta))['Version'] == version
        tag, = [name for name in z.namelist() if name.endswith('.dist-info/WHEEL')]
        assert 'Tag: cp313-cp313-win_amd64' in z.read(tag).decode()
        assert 'Root-Is-Purelib: false' in z.read(tag).decode()
        z.extractall(output/'verified-runtime')
    proof = dict(build_proof, wheel=str(wheel), wheel_sha256=digest(wheel),
                 rollback=str(output/'rollback'/rollback.name), rollback_sha256=digest(rollback))
    (output/'proof.json').write_text(json.dumps(proof, indent=2))
    print(wheel)

if __name__ == '__main__':
    main()
