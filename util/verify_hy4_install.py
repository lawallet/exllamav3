"""Prove that the installed runtime is the verified wheel, without source shadowing."""
import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
assert os.environ['CUDA_VISIBLE_DEVICES']=='2,1,0'
assert os.environ['EXL3_NGRAM_STREAM']=='1'
sys.path.insert(0,str(ROOT/'util'))
from v166_test_progress import pytest_configure
pytest_configure(None)
sys.path.remove(str(ROOT/'util'))
import torch
import exllamav3
import exllamav3_ext

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--proof',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();proof=json.loads(a.proof.read_text())
site=Path('D:/tabbyAPI/venv/Lib/site-packages')
assert Path(exllamav3.__file__).parent==site/'exllamav3'
assert Path(exllamav3_ext.__file__).parent==site
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(Path(exllamav3_ext.__file__))==proof['extension_sha256']
for name,digest in proof['payload_hashes'].items():assert sha(site/name)==digest,name
actual={p.relative_to(site).as_posix() for p in (site/'exllamav3').rglob('*')
        if p.is_file() and p.suffix in ('.py','.cpp','.cu','.h','.cuh')}
assert actual==set(proof['payload_hashes']),dict(extra=sorted(actual-set(proof['payload_hashes'])))
version=importlib.metadata.version('exllamav3')
assert version==proof.get('version','1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1.hy4.1')
assert torch.__version__=='2.9.0+cu128' and torch.version.cuda=='12.8'
assert torch.cuda.device_count()==3
stdio=ctypes.CDLL('ucrtbase.dll')._getmaxstdio();assert stdio>=4096
result=dict(passed=True,version=version,python=sys.version,executable=sys.executable,
    package=exllamav3.__file__,extension=exllamav3_ext.__file__,extension_sha256=proof['extension_sha256'],
    wheel=proof['wheel'],wheel_sha256=proof['wheel_sha256'],source_payloads=len(actual),
    torch=torch.__version__,cuda=torch.version.cuda,stdio=stdio,
    abis={name:getattr(exllamav3_ext,name) for name in proof.get('abis',
          ('native_identity_hc_abi','native_region_abi','native_guard_sequence_abi'))},
    env={k:os.environ[k] for k in ('CUDA_VISIBLE_DEVICES','EXL3_NGRAM_STREAM')},
    devices=[dict(logical=i,name=torch.cuda.get_device_name(i),
                  capability=torch.cuda.get_device_capability(i),
                  uuid=str(torch.cuda.get_device_properties(i).uuid)) for i in range(3)])
assert all(v==1 for v in result['abis'].values())
a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
