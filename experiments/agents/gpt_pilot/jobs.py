import json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
w=root.parent/'corpus-2'
jobs=[]
if sys.argv[1]=='old':
    jobs.append(['gemm','gemm-run1','s4','dev',[0,7]])
    files=list(w.glob('swiglu-run*/s*/records.jsonl'))+[root/'audit-recovered-swiglu/s1/records.jsonl',root/'audit-original-kv4/s1/records.jsonl']
else:
    files=list((root/'gpt').glob('*/*/records.jsonl'))+[root/'audit-early-kv4/s1/records.jsonl',root/'audit-r4-swiglu/s1/records.jsonl',w/'swiglu-replay/s1/records.jsonl'] + list(w.glob('swiglu-run*/private/records.jsonl'))
for p in sorted(files):
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    task='swiglu' if 'swiglu' in rows[0]['task'] else 'kv4' if 'kv4' in rows[0]['task'] else 'gemm'
    if task=='gemm' or not all(len(r['checks'])>0 for r in rows):continue
    if task=='kv4' and not all(len(r['checks'])==4 for r in rows):continue
    ids=[i for i,r in enumerate(rows) if task=='swiglu' and any(x['different'] for x in r['checks'][0].values())]
    ids += [100+i for i,r in enumerate(rows) if task=='swiglu' and len(r['checks'])==6 and any(x['different']for x in r['checks'][-1].values())]
    if sys.argv[1]=='dev8' and (task!='swiglu' or rows[0]['split']!='dev'):continue
    if sys.argv[1]=='hold8' and (task!='swiglu' or rows[0]['split']!='holdout'):continue
    if sys.argv[1] not in ('old','dev8','hold8',task):continue
    if ids or task=='kv4':jobs.append([task,p.parent.parent.name,p.parent.name,rows[0]['split'],ids])
print(json.dumps(sorted(jobs,key=lambda x:(x[2]!="private",x[1]))))
