"""Use the established stdio bootstrap for isolated HY4 native builds."""
import os
from pathlib import Path
import runpy
import sys
assert os.environ['CUDA_VISIBLE_DEVICES']=='2,1,0'
assert os.environ['EXL3_NGRAM_STREAM']=='1'
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from util.v166_test_progress import pytest_configure
pytest_configure(None)
sys.argv=['setup.py',*sys.argv[1:]]
runpy.run_path(str(root/'setup.py'),run_name='__main__')
