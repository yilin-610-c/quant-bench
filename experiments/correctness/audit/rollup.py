"""Regenerate the per-attempt audit from frozen records. No new calls or hidden selection."""
from pathlib import Path
from datetime import datetime
from collections import Counter,defaultdict
import json,csv,hashlib,math,gzip
from qkbench.agent.qserve.study import summarize_archive as summarize, read, choose, eligible, median
from qkbench.bench.catalog import digest

A=Path(__file__).resolve().parent
W=A.parent/'corpus-2'
out=A/'results'
out.mkdir(exist_ok=True)
get=lambda p:json.loads(p.read_text())
def load(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def table(name,rows):
    with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def ref(p):return str(p.relative_to(A.parent))
kv=defaultdict(list)
for r in load(A/'kv4.csv'):kv[r['session'],r['stage']].append(r)
attempts=[];private=[];locks=[];case_rows=[];costs=[];prefix=[]
def inspect(t,folder,step,who,group):
    sub=folder/step
    name=folder.name
    rows=read(sub/'records.jsonl') if (sub/'records.jsonl').exists() else []
    summary=get(sub/'summary.json')
    split='holdout' if step=='private' else 'dev'
    core=dict(group=group,task=t,model=who,session=name,stage=step)
    origin=ref(sub)
    signature=None;backend=None
    if rows:
        anchors=read(W/f'anchors/{t}-official-{split}.jsonl')
        assert summarize(t,rows,anchors,split)==summary,(name,step)
        assert len(rows)==dict(gemm=16,swiglu=12,kv4=10)[t]
        assert all(r['commit'].startswith('f0e298a') and not r['dirty'] for r in rows)
        sol=get(sub/'solution.json')
        assert digest(sol)==summary['solution']
        signature=hashlib.sha256(json.dumps(sol['sources'],sort_keys=True).encode()).hexdigest()
        backend=rows[0]['build_spec']['languages'][0]
    if group=='GPT' and split=='dev':
        api=get(sub/'api.json')
        assert api['model']==who and api['status']=='completed' and api['elapsed']<=600
        u=api['usage'];d=u['input_tokens_details']
        ip={'gpt-6-luna':.1,'gpt-6.1-terra':1,'gpt-6.2-sol':2}[who]
        cached=d['cached_tokens'];written=d.get('cache_write_tokens',0)
        assert u['input_tokens']>=cached+written and u['output_tokens']<=16000
        assert d.get('cache_write_tokens_details',{}).get('ttl_12h_tokens',0)==0
        cache_rate={'gpt-6-luna':.01,'gpt-6.1-terra':.05,'gpt-6.2-sol':.10}[who]
        amount=(ip*(u['input_tokens']-cached+.25*written+5*u['output_tokens'])+cache_rate*cached)/1e6
        costs.append(dict(**core,input_tokens=u['input_tokens'],cached=cached,write_30m=written,output_tokens=u['output_tokens'],rate_input=ip,rate_cached=cache_rate,rate_write_30m=ip*1.25,rate_output=ip*5,estimated_usd=amount,seconds=api['elapsed']))
    checks=[c for r in rows for c in r['checks']]
    category='evaluated'
    strict=current=all_close=ratio99=joint=bounded=exact_status=None
    details=''
    if not rows:
        api=get(sub/'api-1.json')
        category='output_budget' if api['finish_reason']=='length' else 'no_answer' if not (sub/'reply.txt').read_text() else 'packager'
    elif not checks:
        error=rows[0].get('error','')
        if 'illegal memory access' in error:
            category='execution';details='illegal memory access'
        elif 'has no attribute' in error and 'round' in error:
            category='execution';details='triton.language.round unavailable'
        else:
            category='build';details='extension build failure'
    else:
        if t=='kv4':
            items=kv[name,step]
            assert len(items)==20,(name,len(items))
        for i,r in enumerate(rows):
            cs=r['checks']
            assert cs
            s=dict(**core,index=i,kind=r['origin'],role=r['role'],axes=json.dumps(r['workload']['axes']),original=r['status'],n_compare=len(cs),exact=None,min_match=None,max_delta=None,policy=None,all_close=None,tensor99=None,joint=None,bounded=None,only_exact_cache=None,strict_status=None)
            if t=='gemm':
                metrics=[c['Y']for c in cs]
                s.update(exact=all(m['different']==0 for m in metrics),min_match=min(m['matched_ratio']for m in metrics),max_delta=max(m['max_abs']for m in metrics))
                s.update(policy=s['min_match']>=.9999 and s['max_delta']<=.5,all_close=s['min_match']==1,tensor99=s['min_match']>=.99 and s['max_delta']<=.5)
                assert s['policy']==eligible(r)
            if t=='swiglu':
                scores=[c[k]for c in cs for k in ('codes','scales')]
                s.update(exact=all(m['different']==0 for m in scores),max_delta=max(m['max_abs'] for m in scores),policy=all(m['outside']==0 for m in scores))
                assert s['policy']==eligible(r)
            if t=='kv4':
                part=[p for p in items if int(p['case'].split('-')[1])==i]
                assert len(part)==2 and len(cs)==4
                def both(*keys):return all(p[k]=='True' for p in part for k in keys)
                s.update(exact=both('y_exact','byte_exact'),max_delta=max(float(p['max_abs'])for p in part),policy=eligible(r),all_close=both('y_all','byte_exact'),tensor99=both('y_tensor99','joint'),joint=both('y_all','joint'),bounded=both('y_all','bounded'),only_exact_cache=both('byte_exact'),strict_status=r['status']=='matched')
                assert s['strict_status']==s['exact']
            case_rows.append(s)
        these=case_rows[-len(rows):]
        def allof(key):return all(r[key] for r in these) if these[0][key]!=None else None
        strict,current,all_close,ratio99,joint,bounded,exact_status=map(allof,['exact','policy','all_close','tensor99','joint','bounded','strict_status'])
        if t=='gemm'and not current:details='0213 weight order' if name=='gemm-run1' else 'extra +128 on stored offset'
        if t=='kv4'and not joint:details='denominator repeated 32 times'
        if t=='kv4'and joint and not current:details='known FP32 intermediate rounding'
    return dict(**core,category=category,details=details,implementation=backend,scenario_records=len(rows),recorded_checks=len(checks),original_eligible=summary['eligible'],exact=strict,observed_policy=current,all_close=all_close,tensor99=ratio99,joint=joint,bounded=bounded,recommended=joint if t=='kv4' else current,us=summary['cold_us'],baseline_us=summary.get('baseline_us'),speedup=summary.get('ratio'),source_signature=signature,archive=origin)

def best(group,field):
    ok=[r for r in group if r[field] and r['us'] is not None]
    return min(ok,key=lambda r:(r['us'],r['stage']))['stage'] if ok else None

for t in ('gemm','swiglu','kv4'):
    for folder in sorted(W.glob(t+'-run*'))+sorted((A/'gpt').glob(t+'-gpt-*')):
        group='GPT' if folder.parent==A/'gpt' else 'DeepSeek'
        who=folder.name[len(t)+1:] if group=='GPT' else 'deepseek-flash'
        sel=get(folder/'selection.json')
        assert sel['attempts']==(2 if group=='GPT' else 4)
        stages=[]
        for n in range(1,sel['attempts']+1):
            row=inspect(t,folder,f's{n}',who,group)
            stages.append(row);attempts.append(row)
            prefix.append(dict(group=group,task=t,model=who,session=folder.name,after=n,**{k:best(stages,k) for k in ['original_eligible','exact','recommended']}))
        locked=f"s{sel['best']}" if sel['best'] else None
        assert locked==prefix[-1]['original_eligible']
        if locked:
            assert sel['solution']==digest(get(folder/locked/'solution.json'))==digest(get(folder/'private/solution.json'))
            starts=[datetime.fromisoformat(r['started_utc']).timestamp() for r in read(folder/'private/records.jsonl')]
            assert sel['selected_at']<=min(starts)
            p=inspect(t,folder,'private',who,group)
            private.append(p)
        else:
            assert not (folder/'private').exists()
            p={}
        locks.append(dict(**prefix[-1],private_checked=p.get('scenario_records'),original_private=p.get('original_eligible'),strict_private=p.get('exact'),offline_private=p.get('recommended'),cold_us=p.get('us'),baseline_us=p.get('baseline_us'),speedup=p.get('speedup'),scope='diagnostic' if t=='kv4' else 'kernel'))
# Older submissions are replays, not additional corpus-2 optimization sessions.
earlier=[]
for t in ('gemm','swiglu','kv4'):
    for p in [A/('audit-r4-'+t),W/(t+'-replay')] if t!='kv4' else [A/'audit-original-kv4',A/'audit-early-kv4',W/'kv4-replay']:
        earlier.append(inspect(t,p,'s1','deepseek-flash','earlier'))
rescue=inspect('swiglu',A/'audit-recovered-swiglu','s1','deepseek-flash','packager_replay')
assert len(attempts)==54 and len(earlier)==7 and len(private)==17 and len(costs)==18
assert sum(r['estimated_usd']for r in costs)<3
assert len(prefix)==54 and len(locks)==18
assert all(p['original_eligible']==p['recommended'] for p in locks)
assert all(v['category']=='evaluated' for v in earlier)
assert all(p['recommended']for p in private)
def frequency(k,seq):return Counter(p[k]for p in seq)
def show(seq):
    for t in ('gemm','swiglu','kv4'):
        subset=[p for p in seq if p['task']==t]
        print(t,len(subset),frequency('category',subset),frequency('exact',subset),frequency('recommended',subset))
for name,seq in [('attempts',attempts),('older',earlier),('private',private)]:print(name);show(seq)
print('changed prefixes',[(p['session'],p['after'],p['original_eligible'],p['recommended'])for p in prefix if p['original_eligible']!=p['recommended']])
print('exact changes',[(p['session'],p['original_eligible'],p['exact'])for p in locks if p['original_eligible']!=p['exact']])
print('unique code texts',len(set(r['source_signature']for r in attempts+earlier+[rescue])- {None}))
print('total cost',sum(r['estimated_usd']for r in costs))
table('attempts.csv',attempts+earlier)
table('recovered.csv',[rescue])
table('private.csv',private)
table('selection.csv',locks)
table('prefixes.csv',prefix)
table('scenarios.csv',case_rows)
table('usage.csv',costs)
table('kv4.csv',load(A/'kv4.csv'))

# Reconcile single-row witnesses and exact-match alternatives with the original H100 records.
key=lambda x:(x['session'],x['stage'],int(x['case']),str(x['alternate']),int(x['row']))
row_map={key(x):x for x in get(A/'row_check.json')}
swi=load(A/'swi_rows.csv')
assert len(swi)==len(row_map)
paths={}
for row in swi:
    k=key(row);r=row_map[k]
    assert row['interval_ok']=='True'
    good=[test+'/'+div for test in ('normal','divide_rn')for div in ('ordinary','correct_div')if r[test][div]]
    assert good
    tag=k[:2]
    paths[tag]=paths.get(tag,set(good)) & set(good)
    row['h100_explanations']=' '.join(good)
seen=set()
for r in swi:
    tag=key(r)[:2];r['common_expression_for_changed_rows']=bool(paths[tag]);seen.add(tag)
for r in attempts+private+earlier+[rescue]:
    if r['task']=='swiglu' and r['category']=='evaluated':
        assert ((r['session'],r['stage']) in seen)==(not r['exact'])
        p=A.parent/r['archive']/'records.jsonl'
        for i,record in enumerate(read(p)):
            cs=record['checks']
            assert len(cs) in (4,6)
            assert all(v==cs[0]for v in cs[:-2]) and cs[-1]==cs[-2]
            for alt,c in [(False,cs[0]),(True,cs[-1])]:
                actual=sum(int(z['changed'])for z in swi if key(z)[:4]==(r['session'],r['stage'],i,str(alt)))
                assert actual==c['codes']['different'] and c['scales']['different']==0,(p,i,alt)
table('swiglu-rows.csv',swi)
table('swiglu-positions.csv',load(A/'swi_diffs.csv'))
print('rows',len(swi),'groups',len(paths),'no single expression', [k for k,v in paths.items() if not v])
print('execution metadata','H100 80GB HBM3, snapshot f0e298a, suite corpus-2; historical timing only.')
