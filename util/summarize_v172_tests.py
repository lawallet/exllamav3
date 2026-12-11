"""Reconcile interrupted pytest journals and targeted reruns by test identity."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('journals', nargs='+', type=Path)
    parser.add_argument('--junit', nargs='*', type=Path, default=[])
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
                if outcome == 'skipped' and states.get(node, {}).get('outcome') == 'passed':
                    continue
                states[node] = dict(outcome=outcome, journal=str(path))
        history.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    lookup = {}
    for node in collected:
        parts = node.split('::')
        classname = parts[0].removesuffix('.py').replace('/', '.').replace('\\', '.')
        if len(parts) > 2:
            classname += '.' + '.'.join(parts[1:-1])
        lookup[(classname, parts[-1])] = node
    unmapped = []
    for path in args.junit:
        for case in ET.parse(path).iter('testcase'):
            classname = case.get('classname', '').split('.harness.')[-1]
            key = classname, case.get('name')
            node = lookup.get(key)
            if node is None:
                unmapped.append(dict(junit=str(path), classname=key[0], name=key[1]))
                continue
            outcome = ('failed' if case.find('failure') is not None or case.find('error') is not None else
                       'skipped' if case.find('skipped') is not None else 'passed')
            if outcome == 'skipped' and states.get(node, {}).get('outcome') == 'passed':
                continue
            states[node] = dict(outcome=outcome, junit=str(path))
            if outcome == 'skipped':
                states[node]['reason'] = case.find('skipped').get('message')
        history.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    missing = sorted(collected - states.keys())
    failed = sorted(node for node, row in states.items() if row['outcome'] == 'failed')
    skipped = sorted(node for node, row in states.items() if row['outcome'] == 'skipped')
    report = dict(counts=dict(Counter(row['outcome'] for row in states.values())),
                  collected=len(collected), uncompleted=missing, unresolved_failures=failed,
                  skipped=skipped, subtest_events=dict(subtests), journals=history,
                  skip_reasons=dict(Counter(states[node].get('reason', 'not recorded') for node in skipped)),
                  unmapped_xml_cases=unmapped,
                  final_outcomes=states)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('counts', 'collected', 'uncompleted', 'unresolved_failures')}))
    if missing or failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
