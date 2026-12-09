"""Copy unique source bytes, keeping round outcomes and historical evidence separate."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('artifacts/c2_checker')
LINE = re.compile(r'^([\w-]+) \[[\d, ]+\]: (PASS|FAIL)[ \t]*([^\s]*)', re.MULTILINE)


def inventory(archive):
    sources, excluded, runs = {}, [], []
    paths = [p for pilot in ('pilot_v2', 'gpt6_luna_pilot')
             for prefix in ('runs*', 'connectivity*', 'run3-diagnostics')
             for p in (archive / pilot).glob(prefix) if p.is_dir()]
    parents = sorted({s.parent for path in paths for s in path.rglob('round-*.py')})
    for path in parents:
        meta = json.loads((path / 'summary.json').read_text())
        files = sorted(path.glob('round-*.py'))
        rel = str(path.relative_to(archive))
        if ('connectivity' in rel or path.name.startswith('20261104T121556')
                or not meta['valid_for_analysis'] or len(files) != 8):
            excluded.append(dict(path=rel, source_files=len(files), stop=meta.get('stop_reason'),
                                 valid=meta['valid_for_analysis']))
            continue
        trajectory = {t['round']: t for line in (path/'trajectory.jsonl').read_text().splitlines()
                      if (t := json.loads(line))}
        run = dict(id=path.name, model='Luna' if 'luna' in rel else 'DeepSeek', rounds=[])
        runs.append(run)
        for file in files:
            number = int(file.stem.split('-')[1])
            t = trajectory[number]
            cases = {name: 'PASS' if status == 'PASS' else error
                     for name, status, error in LINE.findall(t['feedback'])}
            workloads = [cases.pop(f'workload-{m}-4096-4096', None) for m in (1,64)]
            assert len(cases) == 25, (rel, number, cases)
            data = file.read_bytes()
            key = hashlib.sha256(data).hexdigest()
            entry = sources.setdefault(key, dict(rounds=[], cases=cases, finals=[]))
            assert entry['cases'] == cases
            final = number == meta['best_round']
            hidden = json.loads(meta['final']['feedback']) if final else None
            if final:
                assert data == (path/'best.py').read_bytes() and hidden['passed_cases'] == hidden['cases'] == 8
                entry['finals'].append(run['id'])
            row = dict(source=str(file.relative_to(archive)), round=number, sha256=key,
                       dev_25=all(v=='PASS' for v in cases.values()), workloads=workloads,
                       final=final, hidden_8=hidden['passed'] if final else None,
                       failure_category=t['failure_category'], failure_source=t.get('failure_source'),
                       sol_ratios=t['evaluation']['sol_ratios'])
            run['rounds'].append(row)
            entry['rounds'].append(dict(run=run['id'], **row))
            (ROOT/'sources'/f'{key}.py').write_bytes(data)
    early = json.loads((archive/'t04-deepseek/summary.json').read_text())['runs']
    assert len(runs) == 6 and len(sources) == 37 and sum(len(x['rounds']) for x in runs)==48
    return dict(sources=sources, runs=runs, excluded=excluded,
                t04={r['run_id']:r['failure_sequence'] for r in early})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    (ROOT/'sources').mkdir(parents=True, exist_ok=True)
    (ROOT/'manifest.json').write_text(json.dumps(inventory(parser.parse_args().archive), indent=2))
