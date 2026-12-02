"""Join final unprofiled runs to low-rate external GPU telemetry."""
import csv
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'native-results/hy4-native'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    rows=[]
    for campaign in ('final-short','final-long','padded-table','native-wide','indexer-final','selection-final','installed-smoke','installed-long'):
        root=ROOT/campaign
        gpu=[]
        path=root/'telemetry/gpu.jsonl'
        if path.exists():
            for line in path.read_text().splitlines():
                item=json.loads(line);fields=next(csv.reader([item['csv']],skipinitialspace=True))
                if len(fields)>6 and fields[1]=='2':
                    def number(i):
                        try:return float(fields[i].split()[0])
                        except ValueError:return None
                    gpu.append(dict(time_ns=item['time_ns'],sm_mhz=number(2),power_w=number(4),gpu_busy_percent=number(5),memory_busy_percent=number(6)))
        for p in sorted(root.glob('*.json')):
            d=read(p)
            if not isinstance(d,dict) or 'spec' not in d or 'start_ns' not in d:continue
            # Exclude prefill and a second on each boundary from 1-Hz samples.
            begin=d['start_ns']+int((max(j['ttft'] for j in d['jobs'])+1)*1e9)
            end=d['end_ns']-int(1e9)
            samples=[g for g in gpu if begin<=g['time_ns']<=end]
            telemetry={key:statistics.mean(g[key] for g in samples if g[key] is not None)
                       for key in ('sm_mhz','power_w','gpu_busy_percent','memory_busy_percent')
                       if any(g[key] is not None for g in samples)}
            total=sum(j['job']['new_tokens']-1 for j in d['jobs'])
            row=dict(campaign=campaign,name=d['spec']['name'],spec=d['spec'],
                aggregate_tps=total/max(j['job']['time_generate'] for j in d['jobs']),
                per_job_tps=[(j['job']['new_tokens']-1)/j['job']['time_generate'] for j in d['jobs']],
                cpu_core_equivalents=d['cpu_s']/d['wall_s'],
                note='Process CPU ratio includes prefill; GPU busy is sampled activity, not occupancy or achieved bandwidth.',
                telemetry_samples=len(samples),telemetry=telemetry,memory=d['memory'])
            regions=root/(p.stem+'-native-regions.json')
            if regions.exists():
                entries=read(regions)
                row['region_entries']=len(entries);row['region_replays']=sum(r['replays'] for r in entries)
            rows.append(row)
    (ROOT/'final-summary.json').write_text(json.dumps(rows,indent=2))
    for r in rows:
        if 'warm' not in r['name']:
            print(r['campaign'],r['name'],round(r['aggregate_tps'],2),
                  'cpu',round(r['cpu_core_equivalents'],2),'gpu',r['telemetry'],flush=True)

if __name__=='__main__':main()
