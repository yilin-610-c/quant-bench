"""Join extra traces by exact scenario and solution. No use of trace latencies for speedup."""
from audit import *
from collections import defaultdict
def check_prompt():
    match=[]
    for t,T in tasks.items():
        rr=load(t,0)
        cases=read(C/'public'/t/'scenarios.json')
        prompt=read(C/(t+'-run1')/'s1/messages.json')
        assert all(prompt==read(C/f'{t}-run{n}/s1/messages.json') for n in (1,2,3))
        assert 'KV4 timing is diagnostic only' in prompt[0]['content']
        for x,y in zip([r for r in rr if r['role']=='performance'],cases,strict=True):
            w=x['workload'];z={**w['axes']}
            for k in ('projection','histories'):
                if k in y:z[k]=w[k]
            assert z==y
        for n in (1,2,3):
            base=C/f'{t}-run{n}'
            lock=read(base/'selection.json')
            rr=[read(base/f's{i}/summary.json') for i in range(1,lock['attempts']+1)]
            vals=[(r['cold_us'],i+1) for i,r in enumerate(rr) if r['eligible']]
            assert min(vals)[1]==lock['best']
            assert rr[lock['best']-1]['solution']==lock['solution']
            match.append((t,n))
    print('Input prompt, published configurations and selection rule checked for',len(match),'sessions')

def main(incomplete=False):
    check_prompt()
    ids={(r['task'],r['digest']):r for r in csvread(A/'programs.csv')}
    summary=[];headers=set();counts=Counter()
    for t,T in tasks.items():
        for n in range(4):
            path=A.parent/'performance-analysis'/f'profile-{n}.json' if t=='kv4' else A/f'profile-{t}-{n}.json'
            if incomplete and not path.exists():continue
            f=read(path)
            original=load(t,n)
            key=f['key'];m=ids[T,key];headers.add(f['nsys'])
            ss=[(i,r) for i,r in enumerate(original) if r['performance']]
            assert len(f['checks'])==len(ss)*2
            assert all(all(k.values()) if isinstance(k,dict) else k in ('accepted','matched') for k in f['checks'])
            assert len(f['calls'])==len(ss)*100
            assert all(f['environment'][k]==original[0]['environment'][k] for k in ('gpu','torch','cuda','triton','python','sm','nvcc','arch_list'))
            for case_id,(idx,r) in zip(f['cases'],ss,strict=True):
                assert (case_id,key,f['rev'])==(r['case_digest'],r['solution_digest'],r['commit'])
                cs=[c for c in f['calls'] if c['index']==idx]
                assert len(cs)==100 and set(c['rep'] for c in cs)==set(range(100))
                cts=Counter(tuple(g['name'] for g in x['gpu']) for x in cs)
                assert len(cts)==1,cts
                names=next(iter(cts))
                syncs=[];copybytes=[];kernels=[];active=[];durations=[]
                for c in cs:
                    gs=c['gpu']
                    assert len({g['stream'] for g in gs})==1
                    assert all(a['start_us']+a['duration_us']<=b['start_us']+.01 for a,b in zip(gs,gs[1:]))
                    syncs.append(sum(k in ('cudaStreamSynchronize','cudaDeviceSynchronize','cuStreamSynchronize','cuCtxSynchronize') for k,*_ in c['api']))
                    ks=[g for g in gs if 'grid' in g]
                    kernels.append(len(ks))
                    active.append(sum(k['duration_us'] for k in ks))
                    durations.append(ks[-1]['duration_us'])
                    copybytes.append(tuple(g['size'] for g in gs if 'size' in g))
                assert len(set(kernels))==len(set(syncs))==len(set(copybytes))==1
                if t=='kv4' and not n:
                    assert names[-3:]==('copy2','masked_multihead_attention_kernel','copy8') and syncs[0]==1
                    assert copybytes[0]==(4,2*4096*r['workload']['axes']['M']) and kernels[0]==8
                else:
                    assert syncs[0]==0 and not copybytes[0]
                    if t=='swiglu' and not n:assert names==('silu_and_mul_kernel','quant_kernel')
                    elif t=='gemm' and n==2 and r['workload']['axes']['M']<=32:assert kernels[0]==2 and names[-1]=='finalize_kernel'
                    else:assert kernels[0]==1
                counts.update({(T,n):len(cs)})
                summary.append(dict(task=T,scenario=f'{T}-{idx:02d}',program=m['program'],in_main=m['include_main'],case_id=case_id,calls=len(cs),kernels_per_call=kernels[0],syncs_per_call=syncs[0],copy_bytes_per_call=' + '.join(map(str,copybytes[0])) or '0',sequence=' -> '.join({'copy2':'D2H','copy8':'D2D'}.get(g,g) for g in names),trace_median_sum_kernel_us=median(active),trace_median_last_kernel_us=median(durations),original_cold_median_us_first_round=r['performance']['latency']['cold_l2']['median_us']))
    print('Profiles',sum(counts.values()),counts,headers)
    assert len(headers)==1
    if not incomplete:
        assert len(summary)==92 and sum(counts.values())==9200
        table('traces.csv',summary)
    for t,T in tasks.items():
        for m in sorted({x['program'] for x in summary if x['task']==T and x['program']!='baseline'}):
            rs=[x for x in summary if x['task']==T and x['program']==m]
            b={x['scenario']:x for x in summary if x['task']==T and x['program']=='baseline'}
            faster=sum(r['trace_median_sum_kernel_us']<b[r['scenario']]['trace_median_sum_kernel_us'] for r in rs)
            last=sum(r['trace_median_last_kernel_us']<b[r['scenario']]['trace_median_last_kernel_us'] for r in rs)
            print(T,m,len(rs),'sum_kernel_us lower',faster,'last kernel shorter',last)
if __name__=='__main__':
    import sys
    main('--partial' in sys.argv)
