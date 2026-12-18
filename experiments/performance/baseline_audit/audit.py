"""Offline paired audit of original records. No timing under tracing enters these tables."""
from provenance import A,B,K,W,E,C,read,table,digest,tasks
from statistics import median,geometric_mean as geo
from datetime import datetime
from pathlib import Path
from collections import Counter
import csv,json,math

def csvread(path):return list(csv.DictReader(path.open(encoding="utf-8-sig")))
def load(t,n,j=1):
    if t=='kv4': f=E/'sessions'/(E/f'round-{j}.ok').read_text().strip()/str(n)/'records.jsonl'
    else: f=C/(f'{t}-run{n}/private/records.jsonl' if n else f'anchors/{t}-official-holdout.jsonl')
    return [json.loads(l) for l in f.read_text().splitlines()]
def stats(samples,z):
    s=sorted(r[z] for r in samples)
    assert len(s)==100 and all(x>0 and math.isfinite(x) for x in s)
    def q(p):
        i=int(99*p)
        return s[i]+(s[i+1]-s[i])*(99*p-i)
    return q(.1),median(s),q(.9)
def getmetrics(d):
    p=d['performance']; assert p['warmup']==10 and p['repeats']==100
    assert p.get('flush_bytes',p.get('cache_flush_bytes'))==104857600
    for k in ['pre','post']:
        assert p[k]['status']=='ok' and p[k]['other_compute_processes']==0
    zs={}
    for cond,a in p['latency'].items():
        z=stats(a['samples'],'gpu_us')
        for u,v in zip(['p10_us','median_us','p90_us'],z):assert math.isclose(a[u],v,rel_tol=1e-8)
        zs[cond]=(*z,stats(a['samples'],'wall_us')[1])
    return zs
def main():
    ids={(r['task'],r['digest']):r for r in csvread(A/'programs.csv')}
    old={(r['task'],r['program'],r['scenario'],int(r['round'])):r for r in csvread(E/'final/paired.csv')}
    rows=[];info=[];counts=Counter()
    for t,T in tasks.items():
        for j in range(1,4 if t=='kv4' else 2):
            base=load(t,0,j)
            for n in range(4):
                rs=load(t,n,j)
                assert len(rs)=={'gemm':16,'swiglu':12,'kv4':10}[t]
                meta=ids[T,rs[0]['solution_digest']];name=meta['program'];incl=bool(int(meta['include_main']))
                assert meta['program'].startswith('R'+str(n)+'-') if n else name=='baseline'
                for i,(b,r) in enumerate(zip(base,rs,strict=True)):
                    counts['all_rows']+=1
                    assert r['commit']==(K if t=='kv4' else B) and not r['dirty']
                    assert r['split']=='holdout' and r['private'] and r['suite']['visibility']=='private'
                    assert r['build_spec']['destination_passing_style'] and r['solution_digest']==meta['digest']
                    assert r['status'] in ({'accepted','matched'} if t=='kv4' else {'passed'})
                    assert all(b[k]==r[k] for k in ['task','definition_digest','timer_version','suite','workload','case_digest','policy','effective_seed','origin','role'])
                    assert all(b['environment'][k]==r['environment'][k] for k in ['gpu','torch','cuda','triton','python','driver','sm','nvcc','arch_list'])
                    assert digest([r['workload'],r['effective_seed']])==r['case_digest']
                    if t=='kv4':
                        assert r['policy']['method']=='kv4-joint-v1' and len(r['checks'])==4
                        assert all(q['state_ok'] and q['output_violations']==0 and q['status'] in ('matched','accepted') and q['other_bytes']==0 and q['readback'] is not None for q in r['checks'])
                    else:
                        assert len(r['checks'])==(6 if r['role']=='performance' else 4)
                        assert all(set(q)==({'Y'} if t=='gemm' else {'codes','scales'}) and all(z['passed'] for z in q.values()) for q in r['checks'])
                    assert bool(r['performance'])==(r['role']=='performance')
                    if not r['performance']:continue
                    if t!='kv4':
                        assert r['activation_digest']==b['activation_digest'] and r['alternate_digest']==b['alternate_digest'] and r['activation_digest']!=r['alternate_digest']
                    else:
                        assert 'alternate' in r['workload']
                    x=getmetrics(r);y=getmetrics(b);p=r['performance']
                    assert x.keys()==y.keys()=={'cold_l2','no_eviction' if t=='kv4' else 'warm'}
                    sc=f"{T}-{i:02d}";counts['timed_rows']+=1
                    info.append(dict(task=T,scenario=sc,program=name,round=j,in_main=int(incl),case_id=r['case_digest'],pre_mhz=p['pre']['sm_clock_mhz'],post_mhz=p['post']['sm_clock_mhz'],start_utc=p['pre']['timestamp'],end_utc=p['post']['timestamp'],workspace=p.get('peak_workspace_torch_bytes',''),persistent=p.get('persistent_torch_bytes',''),caller=p.get('caller_bytes',''),cold_us=x['cold_l2'][1],secondary_us=x['no_eviction' if t=='kv4' else 'warm'][1]))
                    if not n:continue
                    key=(T,name,sc,j)
                    if incl:
                        assert key in old and old[key]['case_id']==r['case_digest'] and math.isclose(float(old[key]['speedup']),y['cold_l2'][1]/x['cold_l2'][1],rel_tol=1e-9)
                        counts['pairs_in_main']+=1
                    else: assert key not in old
                    if t!='kv4':
                        assert p['caller_bytes']==b['performance']['caller_bytes']
                        if t=='swiglu':
                            a=r['workload']['axes']
                            assert b['performance']['peak_workspace_torch_bytes']==2*a['M']*a['I']
                            assert p['peak_workspace_torch_bytes']==0
                    for k in x:
                        a1,a2,a3,aw=y[k];c1,c2,c3,cw=x[k]
                        rows.append(dict(task=T,scenario=sc,program=name,round=j,in_main=int(incl),condition=k,baseline_us=a2,submission_us=c2,paired_speedup=a2/c2,wall_ratio=aw/cw,baseline_p10_us=a1,baseline_p90_us=a3,submission_p10_us=c1,submission_p90_us=c3,separated=int(a3<c1 or c3<a1)))
    assert counts['pairs_in_main']==len(old)==90
    table('invocations.csv',info);table('paired-audit.csv',rows)
    print(counts)
    summary=[]
    for T,n,mode,mainflag in sorted({(d['task'],d['program'],d['condition'],d['in_main']) for d in rows}):
        g=[d for d in rows if d['task']==T and d['program']==n and d['condition']==mode]
        byround=sorted(set(z['round'] for z in g))
        r=[geo(z['paired_speedup'] for z in g if z['round']==j) for j in byround]
        w=[geo(z['wall_ratio'] for z in g if z['round']==j) for j in byround]
        print(T,n,mode,len(g),round(median(r),4),round(median(w),4),sum(d['separated'] for d in g))
        summary.append(dict(task=T,program=n,condition=mode,in_main=mainflag,workloads=len(g)//len(byround),rounds=len(r),pairs=len(g),speedup=median(r),wall_ratio=median(w),faster=sum(a['paired_speedup']>1 for a in g),p10_to_p90_disjoint=sum(z['separated'] for z in g)))
    for z in csvread(E/'final/summary.csv'):
        ac=next(r for r in summary if r['task']==z['task'] and r['program']==z['program'] and r['condition']=='cold_l2')
        assert math.isclose(ac['speedup'],float(z['median_speedup']),rel_tol=1e-9)
    table('sensitivity.csv',summary)
    for T in ('T1','T2','T3'):
        print(T,'clocks',sorted(set(d[x] for d in info if d['task']==T for x in ['pre_mhz','post_mhz'])))
if __name__=='__main__':main()
