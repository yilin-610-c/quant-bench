"""Recompute shadow outcomes from saved Y, never from historical pass counts."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

from inputs import ROOT, STABILITY, read_set
from policies import POLICIES, verdicts

TAGS = ('a8_tie','subnormal','zero_row','group_boundary','activation_reuse')


def table(path, rows, columns=None):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(rows, policy):
    if not rows or any(r['invalid'] for r in rows):
        return 'unavailable'
    return 'accept' if all(r[policy] for r in rows) else 'reject'


def compare(rows, policy):
    counts = Counter(classify(value,policy) for value in rows.values())
    population = [v for v in rows.values() if classify(v,'P0')=='accept']
    disagree = sum(classify(v,policy)=='reject' for v in population)
    return dict(accept=counts['accept'],reject=counts['reject'],unavailable=counts['unavailable'],
                p0_accept=len(population),disagree=disagree,
                disagreement_rate=disagree/len(population) if population else None)


def summarize(labels,destination):
    dest = ROOT/destination
    dest.mkdir(exist_ok=False)
    manifest = json.loads((ROOT/'manifest.json').read_text())
    eligible = json.loads((ROOT/'mutants/eligible.json').read_text())
    totals, tags, mutants, decisions, errors, mutant_tags = [],[],[],[],[],[]
    round_counts = []
    for label in labels:
        cases = read_set(label)
        by_source = {}
        for key in manifest['sources']:
            folder = ROOT/'raw'/label/key
            metadata = json.loads((folder/'cases.json').read_text())
            records = []
            by_source[key] = records
            with np.load(folder/'outputs.npz',allow_pickle=False) as arrays:
                for i,(case,record) in enumerate(zip(cases,metadata,strict=True)):
                    err = record['error']
                    for j,ref in enumerate(case.expected):
                        index = f'{i}-{j}'
                        invalid = err is not None or index not in arrays
                        d = {} if invalid else verdicts(arrays[index],ref,case)
                        if not invalid and (arrays[index].shape != ref.shape or
                            arrays[index].dtype != np.float32 or not np.isfinite(arrays[index]).all()):
                            invalid = True
                        records.append(dict(tags=case.tags,invalid=invalid,**d))
                    if err:
                        errors.append(dict(suite=label,sha256=key,case=case.name,**err))
            decisions.append(dict(suite=label,sha256=key,final=bool(manifest['sources'][key]['finals']),
                                  **{p:classify(records,p) for p in POLICIES}))
        for p in POLICIES:
            totals.append(dict(suite=label,policy=p,**compare(by_source,p)))
            rounds = {(k,i):rows for k,rows in by_source.items()
                      for i in range(len(manifest['sources'][k]['rounds']))}
            round_counts.append(dict(suite=label,policy=p,**compare(rounds,p)))
            for tag in TAGS:
                relevant={k:[r for r in rows if tag in r['tags']] for k,rows in by_source.items()}
                present=any(relevant.values())
                tags.append(dict(suite=label,tag=tag,policy=p,covered=present,
                    **compare(relevant if present else {},p)))
        if label not in ('A','R','D','C'):
            continue
        rows = json.loads((ROOT/'mutants'/label/'results.json').read_text())
        for m,allowed in eligible.items():
            selected = [r for r in rows if r['mutant']==m]
            for tag in (None,*TAGS):
                sub = [r for r in selected if tag is None or tag in r['tags']]
                active = [r for r in sub if allowed and r['triggered']]
                for p in POLICIES:
                    misses = sum(r['decisions'][p] for r in active)
                    row = dict(suite=label,mutant=m,policy=p,qualified=allowed,
                               calls=len(sub),triggered=len(active),misses=misses,
                               miss_rate=misses/len(active) if active else None)
                    if tag is None:
                        mutants.append(row)
                    else:
                        mutant_tags.append(dict(tag=tag,**row))
    for name,data in [('policy',totals),('policy_round_weighted',round_counts),('tags',tags),('mutants',mutants),
                      ('mutant_tags',mutant_tags),('decisions',decisions)]:
        table(dest/f'{name}.csv',data)
    (dest/'errors.json').write_text(json.dumps(errors,indent=2))
    if all(s in labels for s in STABILITY):
        stability=[]
        for key in manifest['sources']:
            rows=[r for r in decisions if r['sha256']==key and r['suite'] in STABILITY]
            for p in POLICIES:
                trials = {r['suite']:r[p] for r in rows}
                valid = 'unavailable' not in trials.values()
                stability.append(dict(sha256=key,policy=p,**trials,
                    changed=(len(set(trials.values()))>1 if valid else None)))
        table(dest/'stability.csv',stability)
    if 'C' in labels:
        table(dest/'finals_C.csv',[dict(run=run,**r) for r in decisions if r['suite']=='C'
                                   for run in manifest['sources'][r['sha256']]['finals']])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('output',help='new directory beneath artifacts/c2_checker')
    parser.add_argument('labels',nargs='+')
    args = parser.parse_args()
    summarize(args.labels,args.output)
