"""Verify the candidate wheel against the checkout and tested isolated binary."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
def sha(data): return hashlib.sha256(data).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wheel',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    binary=ROOT/'native-results/hy4-native/package/build/lib.win-amd64-cpython-313/exllamav3_ext.cp313-win_amd64.pyd'
    hashes={}
    with zipfile.ZipFile(a.wheel) as z:
        assert z.testzip() is None
        assert z.read(binary.name)==binary.read_bytes()
        expected=set()
        for path in (ROOT/'exllamav3').rglob('*'):
            if path.is_file() and path.suffix in ('.py','.cpp','.cu','.h','.cuh'):
                name=path.relative_to(ROOT).as_posix();expected.add(name)
                assert z.read(name)==path.read_bytes(),name
                hashes[name]=sha(z.read(name))
        actual={n for n in z.namelist() if n.startswith('exllamav3/') and Path(n).suffix in ('.py','.cpp','.cu','.h','.cuh')}
        assert actual==expected,dict(extra=sorted(actual-expected),missing=sorted(expected-actual))
        metadata,=[n for n in z.namelist() if n.endswith('.dist-info/WHEEL')]
        assert 'Tag: cp313-cp313-win_amd64' in z.read(metadata).decode()
        assert 'Root-Is-Purelib: false' in z.read(metadata).decode()
    # The previous release is a complete, already validated rollback artifact.
    rollback=ROOT/'dist/native-ir-tp-moe-1.6.8/exllamav3-1.6.8+nativeplan.v2.tp.moe1.ds41.1.omp1.pipe1.attn1.wddm1-cp313-cp313-win_amd64.whl'
    assert sha(rollback.read_bytes())=='318a3b731dab8adf6c5f0cee0305be2279e258a914dbe920e31c4f39fe00dc60'
    with zipfile.ZipFile(rollback) as z:
        assert z.testzip() is None
        assert sha(z.read(binary.name))=='fb707b5fc00f78aa2003ffd268b7d2ac9eced81b8ada00556d3d2b989c068bb2'
    proof=dict(wheel=str(a.wheel.resolve()),wheel_sha256=sha(a.wheel.read_bytes()),extension_sha256=sha(binary.read_bytes()),
        rollback=str(rollback),source_payloads=len(hashes),payload_hashes=hashes,
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip())
    a.output.write_text(json.dumps(proof,indent=2))
    print(json.dumps({k:v for k,v in proof.items() if k!='payload_hashes'},indent=2))

if __name__=='__main__':main()
