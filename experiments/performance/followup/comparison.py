"""Check paired, uninstrumented replay evidence before producing summary figures."""
import csv
import math
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime
from statistics import median,geometric_mean as gm
from hardware import HERE as N,write,data,W
from collections import Counter

E = W/'performance-p0'
PROGRAM={'0':'original','4':'updated','1':'R1-S4','2':'R2-S4','3':'R3-S4'}
ORDER=['40123','23401','30124']
ACCEPT={'accepted','matched'}
CONDITIONS=('cold_l2','no_eviction')

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def readlines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9),(a,b)

def check_packages():
    keys=read(N/'expected.json')
    assert {k:v for k,v in keys.items() if k!='4'}==read(E/'expected.json')
    assert (N/'pinned.sh').read_bytes()==(E/'pinned.sh').read_bytes()
    assert (N/'rev').read_bytes()==(E/'rev').read_bytes()
    files={}
    for k,key in keys.items():
        sol=read(N/f'inputs/{k}.json')
        assert digest(sol)==key
        assert sol['spec']['destination_passing_style']==(k!='4')
        files[k]=sol
    assert files['0']['spec']['compile_options']==files['4']['spec']['compile_options']
    src=[{q['path']:q['content'] for q in files[k]['sources']} for k in ('0','4')]
    assert set(src[1])-set(src[0])=={'prepare_pages.cu'}
    assert all(src[0][k]==src[1][k] for k in src[0] if k!='fused_attention.cpp')
    assert src[1]['prepare_pages.cu']==(N/'prepare_pages.cu').read_text()
    old=src[0]['fused_attention.cpp'];new=src[1]['fused_attention.cpp']
    start='PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {'
    assert new.startswith(old.split(start)[0])
    assert start+'\n'+(N/'return_binding.inc').read_text() in new
    return keys

def measure(r,kind):
    p=r['performance']
    assert p['warmup']==10 and p['repeats']==100 and p['flush_bytes']==104857600
    assert set(p['latency'])==set(CONDITIONS)
    for point in ('pre','post'):
        assert not p[point]['other_compute_processes'] and p[point]['status']=='ok'
    stats=p['latency'][kind]
    def quantile(field,q):
        a=sorted(s[field] for s in stats['samples'])
        assert len(a)==100 and all(t>0 and math.isfinite(t) for t in a)
        i=int(q*99)
        return a[i]+(q*99-i)*(a[i+1]-a[i])
    for label,q in [('p10_us',.1),('median_us',.5),('p90_us',.9)]:
        close(quantile('gpu_us',q),stats[label])
    return dict(p10_us=stats['p10_us'],us=stats['median_us'],p90_us=stats['p90_us'],
                wall_us=quantile('wall_us',.5),start=p['pre']['timestamp'],
                sm_pre=p['pre']['sm_clock_mhz'],sm_post=p['post']['sm_clock_mhz'])

def validate(rows,original,key):
    assert len(rows)==10
    for i,(r,prior) in enumerate(zip(rows,original,strict=True)):
        assert r['commit']==(N/'rev').read_text().strip() and not r['dirty']
        assert r['solution_digest']==key and r['private'] and r['split']=='holdout'
        assert r['status'] in ACCEPT and r['timer_version']=='kv4-reset-v1'
        assert r['policy']['method']=='kv4-joint-v1'
        assert r['case_digest']==digest([r['workload'],r['effective_seed']])
        for x in ('workload','case_digest','suite','definition_digest','policy','timer_version','role','commit'):
            assert r[x]==prior[x],(i,x)
        for x in ('gpu','driver','python','torch','cuda','triton','sm','nvcc','arch_list'):
            assert r['environment'][x]==prior['environment'][x],(i,x)
        assert len(r['checks'])==4
        for c in r['checks']:
            assert c['status'] in ACCEPT and c['state_ok'] and c['output_violations']==0
            assert c['unknown_heads']==c['other_bytes']==c['invalid_metadata']==c['missing_heads']==0
            assert c['readback'] is not None
        assert bool(r['performance'])==(i>=5)

def compare(count=3):
    assert 1<=count<=3
    keys=check_packages()
    seed=(E/'round-1.ok').read_text().strip()
    canonical=readlines(E/f'sessions/{seed}/0/records.jsonl')
    rows=[]; checks=[]
    for j,order in enumerate(ORDER[:count],1):
        sub=(N/f'round-{j}.ok').read_text().strip()
        assert sub.startswith(f'r{j}-try')
        starts=[]
        for k in order:
            directory=N/f'sessions/{sub}/{k}'
            assert (directory/'card').read_bytes()==(N/'card').read_bytes()
            rs=readlines(directory/'records.jsonl')
            validate(rs,canonical,keys[k])
            starts.append(datetime.fromisoformat(rs[0]['started_utc']))
            checks.append(dict(round=j,program=PROGRAM[k],accepted=len(rs),timed=sum(bool(r['performance']) for r in rs),
                               solution=keys[k],source=f'sessions/{sub}/{k}/records.jsonl'))
            for i,r in enumerate(rs):
                if r['performance']:
                    for name in CONDITIONS:
                        rows.append(dict(round=j,program=PROGRAM[k],scenario=f'T3-{i:02d}',
                                         histories=' '.join(map(str,r['workload']['histories'])),
                                         mode=name,case_id=r['case_digest'],**measure(r,name)))
        assert starts==sorted(starts)
        # Compare all recorded oracle/error diagnostics for the two baseline bindings.
        old,new=(readlines(N/f'sessions/{sub}/{k}/records.jsonl') for k in ('0','4'))
        assert all(a['checks']==b['checks'] for a,b in zip(old,new,strict=True))
    assert len(rows)==50*count
    ratios=[]; scoped=[]; overview=[]; per_case=[]
    for mode in CONDITIONS:
        for j in range(1,count+1):
            cur=[r for r in rows if r['round']==j and r['mode']==mode]
            reg={(r['scenario'],r['program']):r for r in cur}
            for r in cur:
                s=r['scenario']; old=reg[s,'original']; new=reg[s,'updated']
                ratios.append(dict(**r,original_div_this=old['us']/r['us'],updated_div_this=new['us']/r['us'],
                                   separated=int(r['p90_us']<new['p10_us'] or new['p90_us']<r['p10_us'])))
            for p in PROGRAM.values():
                x=[r for r in ratios if r['mode']==mode and r['round']==j and r['program']==p]
                assert len(x)==5
                def g(f):return gm(r[f] for r in x)
                scoped.append(dict(mode=mode,round=j,program=p,geo_us=g('us'),geo_wall_us=g('wall_us'),
                              original_div_this=g('original_div_this'),updated_div_this=g('updated_div_this'),
                              wins_vs_updated=sum(r['updated_div_this']>1 for r in x)))
        for p in PROGRAM.values():
            a=[r for r in scoped if r['mode']==mode and r['program']==p]
            assert len(a)==count
            def values(f):return [r[f] for r in a]
            def mid(f):return median(values(f))
            record=dict(mode=mode,program=p,rounds=count,median_geo_us=mid('geo_us'),
                    original_div_this=mid('original_div_this'),updated_div_this=mid('updated_div_this'),
                    low_updated=min(values('updated_div_this')),high_updated=max(values('updated_div_this')),
                    wins_vs_updated=sum(values('wins_vs_updated')))
            overview.append(record)
            print(mode,p,*(round(v,4) for v in list(record.values())[3:]))
            for i in range(5,10):
                s=f'T3-{i:02d}'
                b=[r for r in ratios if r['mode']==mode and r['scenario']==s and r['program']==p]
                assert len(b)==count
                v=[r['updated_div_this'] for r in b]
                per_case.append(dict(mode=mode,program=p,scenario=s,histories=b[0]['histories'],
                                median_us=median(r['us'] for r in b),ratio_to_updated_median=median(v),
                                rounds_faster=sum(x>1 for x in v),rounds_with_separated_p10_p90=sum(r['separated'] for r in b)))
    if count==3:
        write('kv4-checks.csv',checks)
        write('kv4-by-round.csv',scoped)
        write('kv4-summary.csv',overview)
        write('kv4-pairs.csv',ratios)
        write('kv4-by-case.csv',per_case)
    return overview

if __name__=='__main__': compare(int(sys.argv[1]) if len(sys.argv)>1 else 3)
