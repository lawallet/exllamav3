"""Package the already-tested isolated build without recompiling its extension."""
import hashlib
import os
from pathlib import Path
import runpy
import sys
import setuptools

ROOT=Path(__file__).resolve().parents[1]
assert os.environ['CUDA_VISIBLE_DEVICES']=='2,1,0'
assert os.environ['EXL3_NGRAM_STREAM']=='1'
sys.path.insert(0,str(ROOT))
from util.v166_test_progress import pytest_configure
pytest_configure(None)
build=ROOT/'native-results/hy4-native/package/build'
binary=build/'lib.win-amd64-cpython-313/exllamav3_ext.cp313-win_amd64.pyd'
before=hashlib.sha256(binary.read_bytes()).hexdigest()
assert before=='dcab2d973508df12bec305ca0bc4a99692a0a564be56373f9400b87f4e8230dc'
original=setuptools.setup
def setup(**kwargs):
    kwargs.setdefault('options',{}).setdefault('build',{})['build_base']=str(build)
    return original(**kwargs)
setuptools.setup=setup
sys.argv=['setup.py','bdist_wheel','--skip-build','--dist-dir',str(build.parent/'wheels'),
          '--bdist-dir',str(build.parent/'wheel-stage')]
runpy.run_path(str(ROOT/'setup.py'),run_name='__main__')
assert hashlib.sha256(binary.read_bytes()).hexdigest()==before,'Packaging changed the tested extension'
