"""Check release payload against the reviewed checkout and rebuilt extension."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    binary = ROOT / 'native-results/v1.6.8-integration/package/build/lib.win-amd64-cpython-313/exllamav3_ext.cp313-win_amd64.pyd'
    hashes = {}
    with zipfile.ZipFile(args.wheel) as wheel:
        assert wheel.testzip() is None
        assert wheel.read(binary.name) == binary.read_bytes()
        for path in (ROOT / 'exllamav3').rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.cpp', '.cu', '.h', '.cuh'):
                name = path.relative_to(ROOT).as_posix()
                content = path.read_bytes()
                assert wheel.read(name) == content, name
                hashes[name] = sha(content)
        metadata, = [name for name in wheel.namelist() if name.endswith('.dist-info/WHEEL')]
        assert 'Tag: cp313-cp313-win_amd64' in wheel.read(metadata).decode()
        assert 'Root-Is-Purelib: false' in wheel.read(metadata).decode()
    premerge = ROOT / 'native-results/v1.6.8-integration/premerge/manifest.json'
    originals = json.loads(premerge.read_text(encoding='utf-8-sig'))
    for row in originals:
        assert sha((ROOT / row['path']).read_bytes()).lower() == row['sha256'].lower(), row['path']
    proof = dict(
        wheel=str(args.wheel.resolve()), wheel_sha256=sha(args.wheel.read_bytes()),
        extension_sha256=sha(binary.read_bytes()), source_payloads=len(hashes),
        preserved_untracked_files=len(originals), payload_hashes=hashes,
        upstream=subprocess.check_output(['git', 'rev-parse', 'v1.6.8'], cwd=ROOT, text=True).strip(),
        branch=subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip(),
    )
    args.output.write_text(json.dumps(proof, indent=2))
    print(json.dumps({k: v for k, v in proof.items() if k != 'payload_hashes'}, indent=2))


if __name__ == '__main__':
    main()
