"""Reconcile interrupted pytest journals and targeted reruns by test identity."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('journals', nargs='+', type=Path)
    args = parser.parse_args()
    states, collected, history, subtests = {}, set(), [], Counter()
    for path in args.journals:
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        for row in rows:
            collected.update(row.get('collection', []))
            node = row.get('nodeid')
            if not node:
                continue
            outcome = row['outcome']
            if row.get('subtest'):
                subtests[outcome] += 1
                continue
            if row['when'] == 'call' or outcome in ('failed', 'skipped'):
                states[node] = dict(outcome=outcome, journal=str(path))
        history.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    missing = sorted(collected - states.keys())
    failed = sorted(node for node, row in states.items() if row['outcome'] == 'failed')
    skipped = sorted(node for node, row in states.items() if row['outcome'] == 'skipped')
    report = dict(counts=dict(Counter(row['outcome'] for row in states.values())),
                  collected=len(collected), uncompleted=missing, unresolved_failures=failed,
                  skipped=skipped, subtest_events=dict(subtests), journals=history,
                  final_outcomes=states)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('counts', 'collected', 'uncompleted', 'unresolved_failures')}))
    if missing or failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
