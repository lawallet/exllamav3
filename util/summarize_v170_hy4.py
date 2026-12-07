"""Compare verified matched HY4 measurements, retaining every measured sample."""
import argparse
import csv
import json
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parents[1]/'native-results/v1.7.0-integration'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=['hy4-short','hy4-dfly-long','hy4-long'], required=True)
    p.add_argument('--gpu-index', type=int, default=2,
                   help='NVML index of the verified CUDA logical 0 GPU for this campaign')
    args = p.parse_args()
    spec = json.loads((BASE/(args.case+'-spec.json')).read_text())
    groups = {}
    for phase in ('baseline','candidate'):
        directory = BASE/(phase+'-extra')/args.case
        verified = json.loads((directory/'verified-pairs.json').read_text())
        names = {r['stock'] for r in verified}
        telemetry = []
        for line in (directory/'telemetry/gpu.jsonl').read_text().splitlines():
            entry = json.loads(line)
            fields = next(csv.reader([entry['csv']]))
            if len(fields) != 14 or fields[1].strip() != str(args.gpu_index):
                continue
            def number(index):
                return float(fields[index].strip().split()[0])
            telemetry.append(dict(time_ns=entry['time_ns'],sm_mhz=number(2),power_w=number(4),
                                  utilization=number(5),temperature=number(8),memory_mib=number(9),
                                  clock_reasons=fields[13].strip()))
        for s in spec:
            name = s['name']
            if not name.endswith('-stock') or s.get('audit') or s.get('warm') or 'warm' in name:
                continue
            assert name in names
            group = name.rsplit('-r',1)[0] if '-r' in name else name.removesuffix('-stock')
            records = groups.setdefault(group, {})
            for mode in ('stock','native'):
                filename = name.removesuffix('-stock')+'-'+mode+'.json'
                row = json.loads((directory/filename).read_text())
                jobs = row['jobs']
                tokens = sum(j['job']['new_tokens'] for j in jobs)
                rounds = max(len(j['draft_stats']) for j in jobs)
                sample = dict(source=str(directory/filename),
                    cohort_tokens_per_s=tokens/row['wall_s'],wall_s=row['wall_s'],
                    per_job_decode_tps=[(j['job']['new_tokens']-1)/j['job']['time_generate'] for j in jobs],
                    per_job_prefill_s=[j['job']['time_prefill'] for j in jobs],
                    per_job_prefill_tps=[(j['job']['prompt_tokens']-j['job']['cached_tokens'])/j['job']['time_prefill']
                                         if j['job']['time_prefill'] else None for j in jobs],
                    ttft=[j['ttft'] for j in jobs],cpu_s=row['cpu_s'],cpu_ms_per_token=row['cpu_s']*1000/tokens,
                    allocated_bytes=sum(g['allocated'] for g in row['memory']['gpu']),
                    cumulative_peak_bytes=sum(g['peak'] for g in row['memory']['gpu']),
                    accepted=sum(j['accepted'] for j in jobs), rejected=sum(j['rejected'] for j in jobs),
                    verification_rounds=rounds,
                    approximate_ms_per_round=1000*max(j['job']['time_generate'] for j in jobs)/rounds if rounds else None,
                    outputs=[dict(tokens=j['tokens'],accepted=j['accepted'],rejected=j['rejected'],draft_stats=j['draft_stats']) for j in jobs])
                points = [p for p in telemetry if row['start_ns']+10**9 <= p['time_ns'] <= row['end_ns']-10**9]
                sample['telemetry'] = dict(samples=len(points),gpu_index=args.gpu_index,
                    means={key:statistics.mean(p[key] for p in points) if points else None
                           for key in ('sm_mhz','power_w','utilization','temperature','memory_mib')},
                    clock_reasons=sorted({p['clock_reasons'] for p in points}))
                records.setdefault(phase+'-'+mode, []).append(sample)
    summary = []
    for group, arms in groups.items():
        medians = {}
        for arm, samples in arms.items():
            medians[arm] = {key:statistics.median(s[key] for s in samples) for key in (
                'cohort_tokens_per_s','wall_s','cpu_s','cpu_ms_per_token','allocated_bytes','cumulative_peak_bytes','accepted','rejected')}
            medians[arm]['per_job_decode_tps'] = [statistics.median(v) for v in zip(*(s['per_job_decode_tps'] for s in samples))]
            medians[arm]['per_job_ttft_s'] = [statistics.median(v) for v in zip(*(s['ttft'] for s in samples))]
            medians[arm]['per_job_prefill_s'] = [statistics.median(v) for v in zip(*(s['per_job_prefill_s'] for s in samples))]
            medians[arm]['per_job_prefill_tps'] = [statistics.median(v) if all(x is not None for x in v) else None
                                                 for v in zip(*(s['per_job_prefill_tps'] for s in samples))]
            medians[arm]['verification_rounds'] = statistics.median(s['verification_rounds'] for s in samples)
            medians[arm]['approximate_ms_per_round'] = (statistics.median(s['approximate_ms_per_round'] for s in samples)
                                                      if samples[0]['approximate_ms_per_round'] is not None else None)
            count = sum(s['telemetry']['samples'] for s in samples)
            medians[arm]['telemetry_samples'] = count
            medians[arm]['telemetry_means'] = {
                key:sum(s['telemetry']['means'][key]*s['telemetry']['samples']
                        for s in samples if s['telemetry']['samples'])/count if count else None
                for key in ('sm_mhz','power_w','utilization','temperature','memory_mib')}
        equivalence = {field:all([j[field] for j in a['outputs']]==[j[field] for j in b['outputs']]
                       for mode in ('stock','native')
                       for a,b in zip(arms['baseline-'+mode],arms['candidate-'+mode]))
                       for field in ('tokens','accepted','rejected','draft_stats')}
        for mode in ('stock','native'):
            assert len(arms['baseline-'+mode]) == len(arms['candidate-'+mode])
        summary.append(dict(workload=group,medians=medians,cross_release_equivalence=equivalence,
            native_change_percent=100*(medians['candidate-native']['cohort_tokens_per_s']/medians['baseline-native']['cohort_tokens_per_s']-1),
            baseline_native_speedup=medians['baseline-native']['cohort_tokens_per_s']/medians['baseline-stock']['cohort_tokens_per_s'],
            candidate_native_speedup=medians['candidate-native']['cohort_tokens_per_s']/medians['candidate-stock']['cohort_tokens_per_s']))
    result = dict(case=args.case,summary=summary,samples=groups,
        notes=['Cohort throughput includes prefill and completion of every request.',
               'Per-job decode rates follow the established (new_tokens-1)/time_generate convention.',
               'Approximate round cost divides the longest generation time by the largest per-job verification count; it is not a fixed-token kernel replay.',
               'One-second NVML samples exclude each request window\'s first and last second; utilization is diagnostic, not a CUDA timeline.',
               'Peak memory is cumulative within each process; retained native graphs also remain resident during stock arms.'])
    (BASE/(args.case+'-comparison.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(summary,indent=2))

if __name__ == '__main__':
    main()
