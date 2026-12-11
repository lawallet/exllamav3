"""Preserve integration inputs without modifying the installed environment."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'native-results/v1.7.2-integration/premerge'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


if __name__ == '__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,1,0'
    OUT.mkdir(parents=True, exist_ok=False)
    untracked = git('ls-files', '--others', '--exclude-standard').splitlines()
    hashes = {}
    for name in untracked:
        source = ROOT / name
        target = OUT / 'untracked' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[name] = sha(source)
    import torch
    import exllamav3
    from exllamav3.ext import exllamav3_ext as ext
    package = Path(exllamav3.__file__).parent
    binary = Path(ext.__file__)
    baseline = OUT / 'baseline'
    shutil.copytree(package, baseline / 'exllamav3', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(binary, baseline / binary.name)
    for name in ('util', 'tests', 'doc'):
        shutil.copytree(ROOT / name, baseline / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT / 'pyproject.toml', baseline / 'pyproject.toml')
    source_hashes = {}
    differences = []
    line_endings_only = []
    for source in (ROOT / 'exllamav3').rglob('*'):
        if source.suffix not in ('.py', '.cpp', '.cu', '.h', '.cuh'):
            continue
        rel = source.relative_to(ROOT)
        source_hashes[rel.as_posix()] = sha(source)
        installed = baseline / rel
        if not installed.exists():
            differences.append(rel.as_posix())
        elif sha(installed) != sha(source):
            if installed.read_text(encoding='utf-8') == source.read_text(encoding='utf-8'):
                line_endings_only.append(rel.as_posix())
            else:
                differences.append(rel.as_posix())
    data = dict(head=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                master=git('rev-parse', 'master'), tag=git('rev-parse', 'v1.7.2'),
                merge_base=git('merge-base', 'HEAD', 'master'), status=git('status', '--short'),
                branches=git('for-each-ref', '--format=%(refname) %(objectname)', 'refs/heads/'),
                untracked_hashes=hashes, source_hashes=source_hashes,
                installed_source_differences=differences, line_endings_only=line_endings_only,
                package=str(package), extension=str(binary),
                extension_sha256=sha(binary), python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                visibility=os.environ['CUDA_VISIBLE_DEVICES'],
                devices=[dict(index=i, name=p.name, uuid=str(p.uuid), memory=p.total_memory)
                         for i in range(torch.cuda.device_count()) for p in [torch.cuda.get_device_properties(i)]])
    (OUT / 'inputs.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    (OUT / 'upstream.diff').write_text(git('diff', '1a572759', 'v1.7.2'), encoding='utf-8')
    print(json.dumps({k: v for k, v in data.items() if k not in ('untracked_hashes', 'source_hashes', 'status', 'branches')}, indent=2))
    assert not differences, 'Installed baseline differs from development source; investigate before benchmarking'

