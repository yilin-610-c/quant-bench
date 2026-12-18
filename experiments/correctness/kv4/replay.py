"""Offline regression only, no generation, selection, timing or rewriting of raw results."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import os
import sys

import numpy as np
import torch
from qkbench.bench.catalog import CATALOG
from qkbench.bench.checker import Policy
from qkbench.bench.kv4_joint import judge, fast_rotation, ACCEPT
from validation.qserve.kv4_replay import inputs, get
from validation.qserve.kv4_acceptance import actual_result

lab=Path(os.environ['lab'])
prev=lab/'kv4-acceptance'
audit=lab/'checker-audit'
work=lab/'kv4-joint-v1'
sys.path.insert(0,str(audit))
from checkkv import sources
policy=Policy.model_validate_json((CATALOG/"qserve_kv4/policy.json").read_text())
plan=get(prev/'study.json')
dist=defaultdict(Counter)
def run(key, name, filename, desired, arg, truth, report):
    y,cache=actual_result(filename,truth)
    r=judge(arg,truth,torch.from_numpy(y),torch.from_numpy(cache.view(np.int8)),policy)
    passed=r['status'] in ACCEPT
    assert (passed and desired=='pass') or r['status']=={'fail':'failed','review':'review'}.get(desired),(name,filename,desired,r)
    if report is not None:
        assert r['output_violations']==int(report)
    dist[key][r['status']]+=1
    dist[key]['fast_heads']+=r['fast_heads']
    dist[key]['fp32_heads']+=r['fp32_heads']
    return r
old=defaultdict(list)
for t in get(prev/'results/observations.json'):old[t["id"]].append(t)
with (audit/'results/kv4.csv').open(encoding='utf-8-sig') as f:
    current={(r['session'],r['stage'],r['case']):r for r in csv.DictReader(f)}
samples=list(sources())
with np.load(prev/'raw/rotation/fast.npz') as fast:
    for meta,args,gold in inputs(lab/'corpus-2',plan,['calibration','validation','dev','holdout','fresh']):
        label=meta['id']
        rot=fast_rotation(args[0].numpy()[:,4096:5120].reshape(-1,8,128),args[2].numpy())
        assert np.array_equal(rot.view('u2'),fast[label].view('u2')), (label,np.sum(rot!=fast[label]))
        dist['rotation']['calls']+=1
        for x in old[label]:
            assert meta['inputs']==x['inputs']
            r=run('history',x['name'],prev/'raw'/x['name']/(label+'.npz'),x['verdict']['joint'],args,gold,x['misses']['0.002'])
            if x['name']=='official':dist['official'][r['status']]+=1
        for n,s,_,src in samples:
            if (n,s,label) not in current:continue
            t=current.pop((n,s,label))
            r=run('audit',n,src/(label+'.npz'),'pass' if t['y_all']=='True' and t['joint']=='True' else 'fail',args,gold,t['violations'])
            assert r['state_ok']==(t['joint']=='True')
        if meta['split']=='dev':
            y,cache=actual_result(audit/'repair-check/s1'/(label+'.npz'),gold)
            diag=judge(args,gold,torch.from_numpy(y),torch.from_numpy(cache.view(np.int8)),policy)
            dist['manual_luna_copy'][diag['status']]+=1
assert not current
print(json.dumps(dist,indent=2))
(work/'regression.json').write_text(json.dumps(dist,indent=2)+'\n')
