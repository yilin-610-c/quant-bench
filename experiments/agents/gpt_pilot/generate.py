"""GPT supplement. Only public bundles and sanitized development feedback enter the request."""
import concurrent.futures, os, signal, time, json, urllib.request, urllib.error, sys, gzip, base64
from pathlib import Path
import fcntl
BASE = Path(__file__).resolve().parent
ARCHIVE = BASE.parent / 'corpus-2'
RATES = {'gpt-6-luna': (.10,.50), 'gpt-6.1-terra': (1.,5.), 'gpt-6.2-sol': (2.,10.)}
TASKS = ('gemm','swiglu','kv4')
NMAX = 16000

def get(path):
    return json.loads(path.read_text())

def write(path, data):
    path.with_suffix('.tmp').write_text(json.dumps(data, ensure_ascii=False, indent=2))
    path.with_suffix('.tmp').replace(path)

def public(task):
    msgs=get(ARCHIVE/f'{task}-run1/s1/messages.json')
    assert [m['role'] for m in msgs]==['system','user']
    public_files=json.loads(msgs[1]['content'])
    allow={'definition.json','problem.md','reference.py','solution.py','sample.safetensors','example.py','workload.jsonl','policy.json','scenarios.json'}
    if task=='swiglu': allow.add('rounding.py')
    assert set(public_files)==allow
    for k,v in public_files.items():
        value=gzip.decompress(base64.b64decode(v)) if k.endswith('safetensors') else v.encode()
        assert value==(ARCHIVE/f'{task}-run1/bundle'/k).read_bytes()
    assert 'up to four submissions' in msgs[0]['content']
    msgs[0]['content']=msgs[0]['content'].replace('up to four submissions','up to two submissions')
    return msgs

def one(model,task,attempt):
    folder=BASE/'gpt'/(task+'-'+model)
    dest=folder/f's{attempt}'
    if (dest/'reply.txt').exists():return
    messages=public(task)
    if attempt==2:
        fp=folder/'s1'/'feedback.json'
        if not fp.exists():return
        fb=get(fp)
        assert set(fb)=={'submission','eligible','development','best_eligible_attempt','best_geomean_us','attempts_left','action'}
        assert fb['submission']==fb['attempts_left']==1
        messages.extend([dict(role='assistant',content=(fp.parent/'reply.txt').read_text()),dict(role='user',content=json.dumps(fb))])
    dest.mkdir(exist_ok=True,parents=True)
    payload=dict(model=model,input=messages,reasoning={'effort':'medium'},store=False,max_output_tokens=NMAX, tools=[],service_tier='default')
    raw=json.dumps(payload,ensure_ascii=False).encode()
    ip,op=RATES[model]
    reserve=2*((len(raw)+2048)*ip+NMAX*op)/1e6
    with (BASE/'api.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dest/'cost.json').exists():return
        total=sum(get(p)['reserved'] for p in BASE.glob('gpt/*/s*/cost.json'))
        if reserve+total>5.0:print('budget',folder.name,flush=True);return
        write(dest/'cost.json',dict(reserved=reserve,estimate=None))
    write(dest/'request.json',payload)
    req=urllib.request.Request('https://api.openai.com/v1/responses',data=raw,headers={'Authorization':'Bearer '+os.environ['OPENAI_API_KEY'],'Content-Type':'application/json'})
    t=time.monotonic()
    try:
        with urllib.request.urlopen(req,timeout=590) as r: a=json.load(r)
    except urllib.error.HTTPError as e:
        try:
            msg=json.loads(e.read())['error']
            reason=[msg.get(i) for i in ('type','code','param')]
        except Exception: reason=[]
        print('http',folder.name,e.code,reason,flush=True)
        write(dest/'http.json',dict(status=e.code,category=reason))
        if e.code in (400,401,403,404,429,422):write(dest/'cost.json',dict(reserved=0,estimate=0))
        return
    except Exception as e:
        print('transport',folder.name,type(e).__name__,flush=True);return
    usage=a.get('usage') or {}
    text=''.join(c.get('text','') for m in a.get('output',[]) if m.get('type')=='message' for c in m['content'] if c.get('type')=='output_text')
    if usage:
        estimate=(usage['input_tokens']*ip+usage['output_tokens']*op)/1e6
        write(dest/'cost.json',dict(reserved=estimate*2,estimate=estimate))
    write(dest/'api.json',dict(model=a.get('model'),usage=usage,status=a.get('status'),incomplete=a.get('incomplete_details'),elapsed=round(time.monotonic()-t,2),start_utc=a.get('created_at')))
    (dest/'reply.txt').write_text(text)
    print(folder.name,attempt,a.get('status'),usage.get('input_tokens'),usage.get('output_tokens'),len(text),flush=True)

if __name__=='__main__':
    for task in TASKS: public(task)
    if sys.argv[1]=='dry':print('3 public bundles verified');sys.exit()
    phase=int(sys.argv[1]);assert phase in (1,2)
    jobs=[(m,t,phase) for t in TASKS for m in RATES if len(sys.argv)==2 or t+'-'+m in sys.argv[2:]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda j:one(*j),jobs))
