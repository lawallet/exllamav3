"""Stage Python-only corrections while proving compiled sources are unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    proof = json.loads(args.parent.read_text())
    old_binary = Path(proof['extension'])
    assert digest(old_binary) == proof['extension_sha256']
    old_library = old_binary.parent
    hashes = {path.relative_to(ROOT).as_posix():digest(path)
              for path in (ROOT/'exllamav3').rglob('*')
              if path.is_file() and path.suffix in ('.py','.cpp','.cu','.h','.cuh')}
    assert set(hashes) == set(proof['source_hashes'])
    changed = []
    for name, expected in proof['source_hashes'].items():
        assert digest(old_library/name) == expected, ('Parent payload mismatch', name)
        if hashes[name] != expected:
            assert Path(name).suffix == '.py', ('Compiled source changed; rebuild required', name)
            changed.append(name)
    args.output.mkdir(parents=True, exist_ok=False)
    library = args.output/'lib.win-amd64-cpython-313'
    shutil.copytree(old_library, library, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in hashes:
        if Path(name).suffix == '.py':
            shutil.copy2(ROOT/name, library/name)
        assert digest(library/name) == hashes[name] == digest(ROOT/name)
    binary = library/old_binary.name
    assert digest(binary) == proof['extension_sha256']
    result = dict(proof, source_hashes=hashes, extension=str(binary.resolve()),
                  refreshed=time.time(), parent_proof=str(args.parent.resolve()),
                  parent_proof_sha256=digest(args.parent), python_changes=changed,
                  method='Python-only refresh; every compiled source and extension byte unchanged')
    (args.output/'build-proof.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(library=str(library), changes=changed), indent=2))

if __name__ == '__main__':
    main()
