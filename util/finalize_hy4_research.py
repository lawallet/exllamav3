"""Summarize HY4 evidence and verify production/package restoration."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'native-results/hy4-flash'
assert os.environ['CUDA_VISIBLE_DEVICES']=='2,1,0'
assert os.environ['EXL3_NGRAM_STREAM']=='1'
sys.path.insert(0,str(ROOT))
from util.v166_test_progress import pytest_configure
pytest_configure(None)
sys.path.remove(str(ROOT))
import torch, exllamav3, exllamav3_ext
from exllamav3.version import __version__

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def save(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2))
package=Path(exllamav3.__file__).parent
assert package==Path('D:/tabbyAPI/venv/Lib/site-packages/exllamav3')
diffs=[str(p.relative_to(ROOT)) for p in (ROOT/'exllamav3').rglob('*.py')
       if not (package/p.relative_to(ROOT/'exllamav3')).exists()
       or p.read_bytes()!=(package/p.relative_to(ROOT/'exllamav3')).read_bytes()]
initial=read(OUT/'facts.json')
proof=dict(branch=git('branch','--show-current'),head=git('rev-parse','HEAD'),
           original_branch_head=git('rev-parse','integration/v1.6.8-native-ir-tp-moe'),
           tracked_diff=git('diff','HEAD'),status=git('status','--short'),
           package=str(package),version=__version__,python=sys.version,executable=sys.executable,
           torch=torch.__version__,cuda=torch.version.cuda,stdio=ctypes.CDLL('ucrtbase.dll')._getmaxstdio(),
           source_python_differences=diffs,
           extension_sha256=hashlib.sha256(Path(exllamav3_ext.__file__).read_bytes()).hexdigest(),
           cuda_devices=[dict(logical=i,name=torch.cuda.get_device_name(i),uuid=str(torch.cuda.get_device_properties(i).uuid)) for i in range(torch.cuda.device_count())],
           package_installed_during_investigation=False,
           archive_hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'guarded-v1').rglob('*') if p.is_file()})
save('restoration-proof.json',proof)
assert proof['head']==proof['original_branch_head']==initial['head']['stdout'].strip()
assert proof['tracked_diff']=='' and not diffs
assert proof['extension_sha256']==initial['extension_sha256']
assert proof['version']==initial['exllamav3']
assert not (ROOT/'exllamav3/modules/native_hy4.py').exists()
assert proof['stdio']==4096

pairs=read(OUT/'implementation-single/comparisons.json')
groups={}
for r in pairs:
    if r['name'].startswith(('audit','warm')):continue
    group=r['name'].split('-r')[0]
    groups.setdefault(group,[]).append(r)
summary={}
for key,rows in groups.items():
    a,b=[statistics.median(r[k]['aggregate_tps'] for r in rows) for k in ('stock','native')]
    detail=[]
    for r in rows:
        for label in ('false','true'):
            d=read(OUT/'implementation-single'/f"{r['name']}-n{label}.json")
            detail.append(dict(native=label=='true',name=r['name'],prompt_tokens=[j['job']['prompt_tokens'] for j in d['jobs']],
                               allocated_gib=[g['allocated']/2**30 for g in d['memory']['gpu']],
                               rss_gib=d['memory']['process']['rss']/2**30,cpu_cores=d['cpu_s']/d['wall_s'],
                               ttft_s=[j['ttft'] for j in d['jobs']],
                               prefill_s=[j['job']['time_prefill'] for j in d['jobs']],
                               iteration_gap_ms=statistics.median([1000*(b[0]-a[0]) for j in d['jobs'] for a,b in zip(j['arrivals'],j['arrivals'][1:])]),
                               native_captures=sum(p['captures'] for plans in d['native'].values() for p in plans),
                               native_replays=sum(p['replays'] for plans in d['native'].values() for p in plans)))
    summary[key]=dict(trials=len(rows),stock_median=a,native_median=b,absolute_change=b-a,percent_change=100*(b/a-1),details=detail)
save('final-comparisons.json',summary)

# Telemetry windows are approximate: result-file modification time minus
# measured wall duration. Profiling windows are excluded because trace export
# happens before the result file is saved.
samples=[]
for line in (OUT/'overhead/telemetry/gpu.jsonl').read_text().splitlines():
    r=json.loads(line);parts=[s.strip() for s in r['csv'].split(',')]
    if len(parts)<14 or not parts[1].isdigit():continue
    if parts[1]!='2':continue
    samples.append(dict(time_ns=r['time_ns'],gpu_percent=float(parts[5].split()[0]),memory_percent=float(parts[6].split()[0]),
                        sm_mhz=float(parts[2].split()[0]),watts=float(parts[4].split()[0])))
telemetry={}
for name in ('stock','native','probe'):
    p=OUT/f'overhead/{name}.json';d=read(p);end=p.stat().st_mtime_ns;start=end-int(d['wall_s']*1e9)
    s=[r for r in samples if start<=r['time_ns']<=end]
    telemetry[name]=dict(approximate_window=True,samples=len(s),
                        medians={k:statistics.median(r[k] for r in s) for k in ('gpu_percent','memory_percent','sm_mhz','watts')} if s else {})
save('telemetry-summary.json',telemetry)
for k,v in summary.items():print(k,round(v['stock_median'],3),round(v['native_median'],3),round(v['percent_change'],2))
print('Restoration verified; telemetry:',json.dumps(telemetry))
