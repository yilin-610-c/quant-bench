"""Verify upstream source provenance, exported problem material & submission locks offline."""
import ast,csv,hashlib,json,subprocess
from pathlib import Path
A=Path(__file__).resolve().parent
W=A.parent
C=W/'corpus-2'
E=W/'performance-p0'
O=Path.home()/'qserve/qserve_bundle/work/OmniServe'
R=W.parents[1]/'.worktrees/qserve-r4'
U='02b2925aa6fa3b92b06316a1524b7f38922cd9c8'
B='f0e298aca5eb54ddce5bfe8fbf0ac3a8f2144e06'
K='5edcbe8a34862b1fda8188ed2cad19fb4a6092e6'
tasks={'gemm':'T1','swiglu':'T2','kv4':'T3'}
def read(p):return json.loads(p.read_text())
def get(repo,rev,p):return subprocess.check_output(['git','-C',str(repo),'show',rev+':'+p],text=True)
def up(p):return get(O,U,p)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def table(path,rows):
    with (A/path).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def compare_sources():
    audit=[]
    flags={}
    for n in ast.parse(up('kernels/setup.py')).body:
        if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in ('CXX_FLAGS','NVCC_FLAGS'):
            flags[n.targets[0].id]=ast.literal_eval(n.value)
    for t,T in tasks.items():
        rev=K if t=='kv4' else B
        j=read(C/f'solutions/{t}-official.json')
        if t=='kv4':assert j==read(E/'inputs/0.json')
        actual=j['spec']['compile_options']
        assert actual['cflags']==flags['CXX_FLAGS']
        assert actual['cuda_cflags']==['--threads=4' if t=='kv4' and k=='--threads=32' else k for k in flags['NVCC_FLAGS']]
        assert actual['ld_flags']==['-lcuda']
        def upstream(f):
            if f=='LICENSE':return 'LICENSE'
            if t=='gemm':return 'kernels/csrc/qgemm/w4a8_per_group/'+f
            if t=='swiglu':return 'kernels/csrc/'+f
            return 'kernels/csrc/fused_attention/fused_attention_pure_dense/'+f
        for s in j['sources']:
            name=s['path'];body=s['content']
            if t=='swiglu' and name=='pybind.cpp':
                path='benchmark/solutions/swiglu_binding.cpp'
                original=get(R,rev,path);match='Project binding';source=rev
                predicted=original
            else:
                source=U;path=upstream(name);original=up(path);match='Identical';predicted=original
                if t=='gemm' and name=='pybind.cpp':
                    predicted=original.replace('"gemm_forward_cuda"','"run"')
                    assert original!=predicted
                    match='Export name only'
                if t=='kv4' and name=='fused_attention.cpp':
                    st='PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {'
                    binding=get(R,rev,'benchmark/solutions/kv4_binding.inc')
                    assert binding==get(R,B,'benchmark/solutions/kv4_binding.inc')
                    predicted=original.replace(st,st+'\n'+binding)
                    assert original!=predicted
                    match='Injected project binding only'
            assert body==predicted,(t,name)
            audit.append(dict(task=T,source_commit=source,file=path,change=match,origin_sha256=sha(original),evaluated_sha256=sha(body)))
    table('source-comparison.csv',audit)
    print(len(audit),'package files including licenses verified')
def lock():
    ll=[]
    for t,T in tasks.items():
        pub=C/f'public/{t}'
        for n in range(4):
            if n:
                session=C/f'{t}-run{n}';lock=read(session/'selection.json')
                sn=f"S{lock['best']}";name=f"R{n}-{sn}"
                sol=read(session/'private/solution.json')
                assert sol==read(session/f"s{lock['best']}/solution.json")
                assert lock['solution']==digest(sol)
                for p in pub.glob('*'):
                    if p.is_file():assert p.read_bytes()==(session/'bundle'/p.name).read_bytes()
                assert set(k.name for k in (session/'bundle').glob('*') if k.is_file())==set(k.name for k in pub.glob('*') if k.is_file())
                feedback=[read(session/f's{i}/feedback.json')['development'] for i in range(1,lock['attempts']+1)]
                observed=sum(sum(x.get('official_us') is not None for x in d) for d in feedback[:-1] if isinstance(d,list))
                rs=session/'private/records.jsonl'
            else:
                sol=read(C/f'solutions/{t}-official.json');name='baseline';observed=''
                rs=C/f'anchors/{t}-official-holdout.jsonl'
            if t=='kv4':assert sol==read(E/f'inputs/{n}.json')
            assert all(r['solution_digest']==digest(sol) and r['commit']==B for r in map(json.loads,rs.read_text().splitlines()))
            assert sol['spec']['destination_passing_style']
            ll.append(dict(task=T,program=name,include_main=int(t!='swiglu' or n!=1),digest=digest(sol),entry=sol['spec']['entry_point'],provided_buffers=True,public_policy=read(pub/'policy.json')['method'],public_baseline_timings_in_earlier_feedback=observed,files=' '.join(s['path'] for s in sol['sources'] if s['path']!='LICENSE')))
    table('programs.csv',ll)
    print('Locked',len(ll),'programs')
if __name__=='__main__':
    compare_sources();lock()
