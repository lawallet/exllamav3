"""Consolidate chronological suite/retry evidence without hiding failed attempts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, nargs='+', required=True,
                        help='Chronological JSONL or JUnit XML evidence files')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases, inputs = {}, []
    priority = {'skipped': 0, 'passed': 1, 'failed': 2}
    for path in args.evidence:
        data = path.read_bytes()
        source = str(path.resolve())
        inputs.append(dict(path=source, sha256=hashlib.sha256(data).hexdigest()))
        outcomes, subtests = {}, Counter()
        def add(node, outcome):
            if node not in outcomes or priority[outcome] > priority[outcomes[node]]:
                outcomes[node] = outcome
        if path.suffix == '.jsonl':
            for line in data.decode('utf-8-sig').splitlines():
                row = json.loads(line)
                for node in row.get('collection', []):
                    cases.setdefault(node, dict(result='not_run', history=[]))
                if 'nodeid' not in row:
                    continue
                if row.get('subtest'):
                    subtests[row['outcome']] += 1
                    if row['outcome'] == 'failed':
                        add(row['nodeid'], 'failed')
                elif row['when'] == 'call' or row['outcome'] != 'passed':
                    add(row['nodeid'], row['outcome'])
        else:
            def xml_key(node):
                filename, *parts = node.split('::')
                return filename.removesuffix('.py').replace('/', '.') + (
                    '.' + '.'.join(parts[:-1]) if len(parts)>1 else ''), parts[-1]
            lookup = {xml_key(node):node for node in cases}
            for case in ET.fromstring(data).iter('testcase'):
                key = case.get('classname'), case.get('name')
                if key not in lookup:
                    matches = [node for (classname, name), node in lookup.items()
                               if name == key[1] and key[0].endswith('.'+classname)]
                    assert len(matches) == 1, ('JUnit case missing/ambiguous in suite collection', key)
                    lookup[key] = matches[0]
                result = ('failed' if case.find('failure') is not None or case.find('error') is not None
                          else 'skipped' if case.find('skipped') is not None else 'passed')
                add(lookup[key], result)
        inputs[-1]['subtests'] = dict(subtests)
        inputs[-1]['outcomes'] = dict(Counter(outcomes.values()))
        for node, result in outcomes.items():
            case = cases.setdefault(node, dict(result='not_run', history=[]))
            case['history'].append(dict(result=result, evidence=source))
            # Default-registry or opt-in skips never erase actual execution.
            if result != 'skipped' or case['result'] in ('not_run', 'skipped'):
                case['result'] = result
    report = dict(total=len(cases), counts=dict(Counter(c['result'] for c in cases.values())),
                  failed=[n for n,c in cases.items() if c['result']=='failed'],
                  not_run=[n for n,c in cases.items() if c['result']=='not_run'],
                  inputs=inputs, cases=cases)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(dict(total=report['total'], counts=report['counts'],
                          failed=report['failed'], not_run_count=len(report['not_run'])), indent=2))


if __name__ == '__main__':
    main()
