"""Apply the established CRT bootstrap before an existing model validator."""
import runpy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from v166_test_progress import pytest_configure
pytest_configure(None)
if __name__=='__main__':
    sys.argv=sys.argv[1:]
    runpy.run_path(sys.argv[0],run_name='__main__')
