"""Check exact Y and all cache bytes from independent unscored confirmation passes."""
from comparison import read,N,check_packages,readlines,write,ACCEPT,CONDITIONS
from collections import Counter
from statistics import median
from pathlib import Path

def proof():
    keys=check_packages()
    tr=N/'trace'
    r1=(N/'round-1.ok').read_text().strip()
    left=read(tr/'equivalence-0.json')
    right=read(tr/'equivalence-4.json')
    assert len(left)==len(right)==20
    canonical=readlines(N/f'sessions/{r1}/0/records.jsonl')
    result=[]
    for i,(a,b) in enumerate(zip(left,right,strict=True)):
        assert (a['scenario'],a['alt'])==(i//2,bool(i%2))
        assert (b['scenario'],b['alt'])==(i//2,bool(i%2))
        assert a['case_digest']==b['case_digest']==canonical[i//2]['case_digest']
        assert a['status']==b['status']==canonical[i//2]['checks'][2*(i%2)]['status']
        assert a['inputs']==b['inputs'] and len(a['inputs'])==4
        assert a['status'] in ACCEPT and b['status'] in ACCEPT
        if i%2: assert a['inputs']!=left[i-1]['inputs']
        result.append(dict(scenario=f'T3-{i//2:02d}',variant='alt' if i%2 else 'main',
                           equal_inputs=True,equal_y=a['y']==b['y'],equal_entire_cache=a['cache']==b['cache'],
                           status_original=a['status'],status_updated=b['status']))
    write('byte-checks.csv',result)
    print('Byte match Y, full cache',sum(r['equal_y'] for r in result),sum(r['equal_entire_cache'] for r in result))
    assert all(r['equal_y'] and r['equal_entire_cache'] for r in result)
    trace=[]
    for n in ('0','4'):
        f=read(tr/f'profile-{n}.json')
        rows=readlines(N/f'sessions/{r1}/{n}/records.jsonl')
        assert f['key']==keys[n] and f['rev']==rows[0]['commit']
        assert f['cases']==[x['case_digest'] for x in rows[5:]]
        assert len(f['calls'])==500 and len(f['checks'])==10 and set(f['checks'])<=ACCEPT
        for k in ('gpu','sm','cuda','torch','triton','nvcc','python'):
            assert f['environment'][k]==rows[0]['environment'][k]
        for i in range(5,10):
            runs=[v for v in f['calls'] if v['index']==i]
            assert len(runs)==100 and set(v['rep'] for v in runs)==set(range(100))
            seqs=Counter();syncs=Counter();counts=Counter()
            for v in runs:
                ops=v['gpu']
                assert len({u['stream'] for u in ops})==1
                seq=tuple(g['name'] for g in ops)
                seqs[seq]+=1
                counts[sum('grid' in g for g in ops)]+=1
                syncs[sum(a[0] in ('cudaDeviceSynchronize','cudaStreamSynchronize','cuStreamSynchronize','cuCtxSynchronize') for a in v['api'])]+=1
                if n=='0':
                    assert seq[-3:]==('copy2','masked_multihead_attention_kernel','copy8')
                    assert ops[-3]['size']==4 and ops[-1]['size']==8192*rows[i]['workload']['axes']['M']
                else:
                    assert seq==('prepare_kv4_pages','masked_multihead_attention_kernel'),seq
            assert len(seqs)==1 and counts=={8 if n=='0' else 2:100}
            assert syncs=={1 if n=='0' else 0:100}
            core=lambda v:next(x for x in v['gpu'] if x['name']=='masked_multihead_attention_kernel')
            assert len({(tuple(core(v)['grid']),core(v)['threads_x']) for v in runs})==1
            trace.append(dict(program='original' if n=='0' else 'updated',scenario=f'T3-{i:02d}',
                         calls=len(runs),launches_per_call=next(iter(counts)),syncs_per_call=next(iter(syncs)),
                         sequence=' -> '.join({'copy2':'GPU-to-CPU','copy8':'GPU-to-GPU'}.get(s,s) for s in next(iter(seqs))),
                         attention_grid='x'.join(map(str,core(runs[0])['grid'])),block_x=core(runs[0])['threads_x'],
                         trace_only_attention_us=median(core(v)['duration_us'] for v in runs)))
    assert all(x['attention_grid']==y['attention_grid'] and x['block_x']==y['block_x'] for x,y in zip(trace[:5],trace[5:]))
    write('observed-kv4.csv',trace)
    print('Trace confirmed',sum(r['calls'] for r in trace),'calls by shape')
if __name__=='__main__':proof()
