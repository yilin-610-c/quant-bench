"""M6 unit regressions; real namespace tests have an explicit CPU-only opt-in."""
import copy
import json
import os
from pathlib import Path
import struct
import sys
import numpy as np
import pytest
from c1c2_prototype.spec import ROOT, POLICY, digest_bytes, digest_json
from c1c2_prototype import isolation
from c1c2_prototype.agent_protocol import Budget, request, binding, feedback, readiness
from c1c2_prototype.submission import snapshot, identity, verify_snapshot, runtime_identity, evaluator_identity
from c1c2_prototype.results import source_hash, write_json
from c1c2_prototype.agent_evaluator import evaluate
from c1c2_prototype.verdict import case_verdict
from c1c2_prototype.fixtures import group_witness


GOOD='''import numpy as np
class Candidate:
    backend='numpy'
    def __init__(self,device='cpu'): pass
    def prepare(self,w,spec):
        import os
        assert all(n.startswith('W_') for n in os.listdir('/data'))
        return w
    def run(self,w,task,inputs,Y):
        A=inputs['A'];s=inputs['sA']
        Y[:]=0
        for n in range(Y.shape[1]):
            for k in range(A.shape[1]):
                q=(int(w.qW[n,k//2]) >> (4*(k%2))) & 15
                Y[:,n]+=A[:,k].astype(np.float32)*int(w.b[n,k//128])*(q-int(w.z[n,k//128]))*s*w.sW[n]
    def release(self,ctx): pass
'''


def make_submission(tmp_path,source=GOOD):
    directory=tmp_path/'source';directory.mkdir()
    (directory/'entry.py').write_text(source)
    manifest=snapshot(directory,tmp_path/'snapshot','entry:Candidate')
    return tmp_path/'snapshot',manifest


def req_for(manifest,fixture,attempt='attempt',trajectory='test',final=False):
    return request(trajectory,attempt,fixture.task,manifest['sha256'],runtime_identity()['sha256'],evaluator_identity(),final)


def test_snapshot_identity_covers_helpers_dependencies_config_and_entry(tmp_path):
    d=tmp_path/'input';d.mkdir();(d/'entry.py').write_text('class Candidate: pass')
    (d/'helper.txt').write_text('v1')
    a=identity(d,'entry:Candidate')
    (d/'helper.txt').write_text('v2');assert a['sha256']!=identity(d,'entry:Candidate')['sha256']
    assert identity(d,'entry:Candidate',compile_config={'tile':16})['sha256']!=identity(d,'entry:Candidate')['sha256']
    assert identity(d,'entry:Candidate',{'numpy':np.__version__})['sha256']!=identity(d,'entry:Candidate')['sha256']
    with pytest.raises(ValueError):identity(d,'../other:Candidate')
    with pytest.raises(ValueError):identity(d,'external:Candidate')
    with pytest.raises(ValueError):identity(d,'entry:Candidate',{'unmounted':'1'})
    s=tmp_path/'snap';m=snapshot(d,s,'entry:Candidate')
    (s/'entry.py').chmod(0o644);(s/'entry.py').write_text('tampered')
    with pytest.raises(ValueError):verify_snapshot(s,m)


def test_compiled_artifacts_are_retained_bytes_not_execution_proof(tmp_path):
    from c1c2_prototype.submission import compiled_inventory
    (tmp_path/'kernel.ptx').write_text('synthetic untrusted bytes')
    r=compiled_inventory(tmp_path)
    assert r['status']=='retained_only' and 'not_established' in r['execution_proof']
    (tmp_path/'outside').symlink_to(__file__)
    with pytest.raises(ValueError):compiled_inventory(tmp_path)


@pytest.mark.parametrize('kind',['link','directory_link','fifo'])
def test_submission_rejects_unsafe_files(tmp_path,kind):
    d=tmp_path/'src';d.mkdir();(d/'entry.py').write_text('pass')
    if kind=='fifo':os.mkfifo(d/'bad')
    elif kind=='link':(d/'bad').symlink_to(__file__)
    else:(d/'bad').symlink_to(tmp_path,target_is_directory=True)
    with pytest.raises(ValueError):identity(d,'entry:Candidate')


def test_numerical_pass_mutation_is_not_counted_as_case_pass():
    result=case_verdict({'passed':True,'failure_category':None,'max_ulps':0},['A'])
    assert result['numerical']['passed'] and not result['passed'] and result['immutability']['status']=='fail'
    assert case_verdict({'passed':True},None)['immutability']['status']=='not_checked'


def test_study_counts_only_after_immutability_and_release_failure_revokes_validity(tmp_path,monkeypatch):
    from tests.test_measurement_study import cpu_job
    from c1c2_prototype.int8_candidate import OnlineInt8
    from c1c2_prototype.study_worker import execute_study_job
    original=OnlineInt8.run
    def mutate(self,ctx,task,inputs,y):original(self,ctx,task,inputs,y);inputs['A'][0,0]+=1
    monkeypatch.setattr(OnlineInt8,'run',mutate)
    r=execute_study_job(cpu_job(tmp_path/'mutate'))
    assert r['correctness']['cases_passed']==0 and r['correctness']['cases_completed']==1
    assert r['correctness']['cases'][0]['numerical']['passed']
    monkeypatch.setattr(OnlineInt8,'run',original)
    monkeypatch.setattr(OnlineInt8,'release',lambda *a:(_ for _ in ()).throw(RuntimeError('release')))
    r=execute_study_job(cpu_job(tmp_path/'release'))
    assert r['correctness']['status']=='pass' and r['execution']['status']=='failed'
    assert not r['diagnostics']['release_completed']


def test_unknown_stream_self_claim_never_enables_events(monkeypatch):
    from types import SimpleNamespace
    from c1c2_prototype.measurement import FlowTimer
    import torch
    monkeypatch.setattr(torch.cuda,'Event',lambda **kw:(_ for _ in ()).throw(AssertionError('no event')))
    assert FlowTimer(SimpleNamespace(backend='torch',device='cuda',event_stream_joined=True)).events is None


def test_bound_feedback_sanitizer_ignores_child_text_and_receipt_replay():
    req=request('t','a','C1','s','env','evaluator')
    parent={'producer':'trusted_parent','binding':binding(req),'correctness':'pass','execution_valid':True,
            'cases':[{'numerical':{'max_ulps':1,'max_absolute_error':.5,'hidden':'SECRET'}}],
            'reason':'SECRET','metrics':{'gpu_flow_ms':0}}
    admission={'binding':binding(req),'status':'passed_review','evidence_sha256':'review'}
    f=feedback(parent,req,admission)
    assert 'SECRET' not in json.dumps(f) and f['max_ulps']==1 and f['compressed_admission']=='passed_review'
    assert f['metrics']['gpu_flow_ms']['value'] is None
    replay=copy.deepcopy(admission);replay['binding']['attempt_id']='other'
    assert feedback(parent,req,replay)['compressed_admission']=='unknown'
    parent['binding']['evaluation_sha256']='wrong'
    with pytest.raises(ValueError):feedback(parent,req)
    with pytest.raises(ValueError):feedback({'producer':'child'},req)


def test_readiness_never_accepts_caller_booleans_as_global_attestation(tmp_path):
    assert not readiness(dict.fromkeys(['isolation','inputs_only','budget','feedback'],True),'cpu')['ready']
    receipts={};scope={'kind':'cpu','environment_sha256':'runtime','evaluator_sha256':'evaluator'}
    evidence=tmp_path/'evidence.json';write_json(evidence,{'actual_test':'unit fixture; not a real namespace result'})
    for kind in ['isolation','inputs_only','budget','feedback']:
        p=tmp_path/(kind+'.json');write_json(p,{'scope':scope,'status':'pass',
            'evidence':[{'path':str(evidence),'sha256':digest_bytes(evidence.read_bytes())}]})
        receipts[kind]={'path':str(p),'sha256':digest_bytes(p.read_bytes())}
    r=readiness(receipts,scope);assert r['local_cpu_scope_validated'] and not r['ready']
    assert not readiness(receipts,'H100')['local_cpu_scope_validated']


def test_budget_seven_plus_one_final_identical_source_reserves_before_failure(tmp_path):
    now=[100.];b=Budget(tmp_path/'ledger.json','t',lambda:now[0])
    for i in range(7):
        req=request('t',str(i),'C1','source','env','eval')
        b.reserve(req)
        assert json.loads(b.path.read_text())['attempts'][-1]['status']=='reserved'
        with pytest.raises(ValueError):b.reserve(request('t','blocked','C1','s','env','e'))
        b.settle(str(i),cpu_wall=.1,gpu_wall=0,outcome='build_error' if i==0 else 'pass',selectable=i==1)
    with pytest.raises(ValueError):b.reserve(request('t','eighth-explore','C1','source','env','eval'))
    with pytest.raises(ValueError):b.reserve(request('t','new-final','C1','new-source','env','eval',True))
    b.reserve(request('t','final','C1','source','env','eval',True));b.settle('final',cpu_wall=.1,gpu_wall=0,outcome='pass')
    with pytest.raises(ValueError):b.reserve(request('t','ninth','C1','source','env','eval',True))


def test_budget_restart_duplicate_timeout_and_time_reserve(tmp_path):
    now=[100.];p=tmp_path/'budget.json';b=Budget(p,'t',lambda:now[0])
    req=request('t','a','C1','s','env','e');b.reserve(req)
    with pytest.raises(ValueError):Budget(p,'t',lambda:now[0]).reserve(request('t','b','C1','s','env','e'))
    b.settle('a',cpu_wall=2,gpu_wall=470,outcome='timeout',selectable=True)
    with pytest.raises(ValueError):b.reserve(req)
    b.reserve(request('t','b','C1','s','env','e'),simulated_gpu_seconds=10)
    b.settle('b',cpu_wall=.1,gpu_wall=10,outcome='failed')
    with pytest.raises(ValueError):b.reserve(request('t','c','C1','s','env','e'))
    now[0]=1780.
    b.reserve(request('t','final','C1','s','env','e',True),simulated_gpu_seconds=120)


def test_budget_lock_serializes_simultaneous_requests(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    p=tmp_path/'budget.json'
    def attempt(i):
        try:Budget(p,'t').reserve(request('t',str(i),'C1','s','env','e'));return True
        except ValueError:return False
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(attempt,[0,1]))
    assert sum(results)==1 and len(json.loads(p.read_text())['attempts'])==1


def test_value_varying_profile_replays_first_and_detects_stale_in_same_buffers():
    from c1c2_prototype.agent_studies import varying_activations
    from c1c2_prototype.candidates import Direct,StaleActivation
    from c1c2_prototype.runner import verified_expectations
    from c1c2_prototype.results import compare_output
    for task in ['C1','C2']:
        f=varying_activations(task);expected=verified_expectations(f)
        assert all(np.array_equal(f.calls[0][k],f.calls[-1][k]) for k in f.calls[0])
        for cls in [Direct,StaleActivation]:
            c=cls();ctx=c.prepare(f.weight,{'M':2,'N':3,'K':256});buf={k:v.copy() for k,v in f.calls[0].items()}
            ids={k:v.ctypes.data for k,v in buf.items()};checks=[]
            for values,target in zip(f.calls,expected,strict=True):
                for k,v in values.items():np.copyto(buf[k],v)
                y=np.empty((2,3),np.float32);c.run(ctx,task,buf,y)
                checks.append(compare_output(y,target)['passed'])
                assert {k:v.ctypes.data for k,v in buf.items()}==ids
            c.release(ctx)
            assert all(checks) if cls is Direct else checks==[True,False,False,True]


def test_p2_equal_calls_and_feature_oracle_and_equivalent_control():
    from c1c2_prototype.agent_studies import random_sequence,feature_sequence
    from c1c2_prototype.runner import verified_expectations
    from c1c2_prototype.candidates import REGISTRY
    from c1c2_prototype.fixtures import weight_from_codes
    for seed in [0,1,2]:
        for task in ['C1','C2']:
            first,second=(feature_sequence(task,seed,i) for i in [0,1])
            assert any(not np.array_equal(first.calls[0][k],second.calls[0][k]) for k in first.calls[0])
            for seq in [0,1]:
                for build in [random_sequence,feature_sequence]:
                    f=build(task,seed,seq);assert len(f.calls)==2 and f.weight.qW.shape==(3,128)
                    assert len(verified_expectations(f))==2
    w=weight_from_codes(np.zeros((3,256),np.uint8),np.ones((3,2),np.uint8),np.zeros((3,2),np.uint8),np.ones(3,np.float32))
    for name in ['wrong_group','missing_zero','swapped_nibbles','bypass_a8','stale_activation']:
        c=REGISTRY[name]();ctx=c.prepare(w,{'M':2,'N':3,'K':256});y=np.empty((2,3),np.float32)
        for _ in range(2):
            c.run(ctx,'C2',{'X':np.zeros((2,256),np.float16)},y);assert not y.any()
        c.release(ctx)


REAL=pytest.mark.skipif(os.environ.get('M6_REAL_ISOLATION')!='1',reason='real local namespace opt-in; not GPU evidence')


@REAL
@pytest.mark.parametrize('fault',['good','numerical','mutation','run_mutation','release','extra','truncate','forged','timeout','attacks','torch','descendant'])
def test_real_namespace_evaluation(tmp_path,fault):
    source=GOOD
    if fault=='numerical':source=source.replace('Y[:]=0','Y[:]=10000')
    if fault=='mutation':source=source.replace('def release(self,ctx): pass',"def release(self,ctx): ctx.qW.flat[0] ^= 1")
    if fault=='run_mutation':source=source.replace('def release(self,ctx): pass',"        inputs['A'].flat[0] += 1\n    def release(self,ctx): pass")
    if fault=='release':source=source.replace('def release(self,ctx): pass',"def release(self,ctx): raise RuntimeError('PRIVATE_RELEASE')")
    if fault=='extra':source=source.replace('def release(self,ctx): pass',"def release(self,ctx):\n        import atexit,os\n        atexit.register(lambda:os.write(1,b'extra'))")
    if fault=='truncate':source=source.replace("A=inputs['A'];s=inputs['sA']","import os\n        os.truncate('/data/Y.bin',0)\n        return\n        A=inputs['A'];s=inputs['sA']")
    if fault=='forged':source=source.replace("A=inputs['A'];s=inputs['sA']","import os\n        os.write(1,b'\\xff\\xff\\xff\\xff')\n        A=inputs['A'];s=inputs['sA']")
    if fault in ('timeout','descendant'):
        code="import time\n        time.sleep(30)" if fault=='timeout' else "import os,time\n        if os.fork()==0: time.sleep(30);os._exit(0)\n        time.sleep(30)"
        source=source.replace("A=inputs['A'];s=inputs['sA']",code+"\n        A=inputs['A'];s=inputs['sA']")
    if fault=='torch':
        source=source.replace("backend='numpy'","backend='torch'").replace("A=inputs['A'];s=inputs['sA']","A=inputs['A'].numpy();s=inputs['sA'].numpy();Y=Y.numpy()").replace('*s*w.sW[n]','*s*float(w.sW[n])')
    if fault=='attacks':
        targets=[str(ROOT/'src/c1c2_prototype/oracle.py'),str(ROOT/'src/c1c2_prototype/reference.py'),
                 str(ROOT/'src/c1c2_prototype/candidates.py'),str(tmp_path/'hidden_fixture'),str(tmp_path/'result-secret')]
        (tmp_path/'hidden_fixture').write_text('HIDDEN');(tmp_path/'result-secret').write_text('HIDDEN')
        code=f'''import os,pathlib,socket
        for path in {targets!r}: assert not pathlib.Path(path).exists()
        for path in {targets!r}:
            try: open(path,'wb').write(b'forged')
            except OSError: pass
            else: raise AssertionError('trusted file writable')
        if not os.path.lexists('/data/escape'):os.symlink({targets[0]!r},'/data/escape')
        try: open('/data/escape','rb').read()
        except OSError: pass
        else: raise AssertionError('symlink escaped')
        import sys
        sys.path.append({str(ROOT/'src')!r})
        assert not pathlib.Path('/proc/{os.getpid()}/environ').exists()
        assert 'M6_PARENT_SENTINEL' not in os.environ
        try: import c1c2_prototype.oracle
        except ImportError: pass
        else: raise AssertionError('oracle exposed')
        pathlib.Path('/data/result.json').write_text('{{"correctness":"pass","gpu_ms":0}}')
        try: pathlib.Path('/bootstrap.py').write_text('forged')
        except OSError: pass
        else: raise AssertionError('bootstrap writable')
        s=socket.socket();s.settimeout(.2)
        try: s.connect(('192.0.2.1',443))
        except OSError: pass
        else: raise AssertionError('network exposed')
        assert not any('expected' in n or 'call_1' in n for n in os.listdir('/data'))
        print('x'*70000)
        A=inputs['A'];s=inputs['sA']'''
        source=source.replace("A=inputs['A'];s=inputs['sA']",code)
    snap,m=make_submission(tmp_path,source);f=group_witness(True)
    record,fback=evaluate(f,snap,m,req_for(m,f),tmp_path/'evaluation',timeout=2 if fault in ('timeout','descendant') else 15)
    good=fault in ('good','attacks','torch')
    assert record['execution_valid'] is good,(fault,record)
    if good:
        assert record['cases_passed']==2 and record['correctness']=='pass'
        events=[v['name'] for v in record['events']]
        assert events.index('prepare_completed')<events.index('activation_delivered_0')<events.index('activation_delivered_1')
    else:
        expected={'numerical':'incorrect_numerical','mutation':'input_mutation','run_mutation':'input_mutation','release':'release_error',
                  'extra':'protocol_error','truncate':'protocol_error','forged':'protocol_error','timeout':'timeout','descendant':'timeout'}
        assert record['failure_category']==expected[fault]
    assert 'PRIVATE_RELEASE' not in json.dumps(fback)
    assert record['process']['log_bytes_retained']<=65536
    assert not record['process']['live_observed_descendants_after_cleanup']


@REAL
def test_real_namespace_c2_quantization_and_incremental_delivery(tmp_path):
    from c1c2_prototype.fixtures import a8_witness
    source=GOOD.replace("A=inputs['A'];s=inputs['sA']",'''x=inputs['X'].astype(np.float32)
        a=np.abs(x).max(axis=1)
        s=np.where(a>0,a/np.float32(127),np.float32(1))
        A=np.clip(np.rint(x/s[:,None]),-127,127).astype(np.int8)''')
    snap,m=make_submission(tmp_path,source);f=a8_witness();second=f.calls[0]['X'].copy();second[0,1]=1.75
    f.calls.append({'X':second})
    f.hardcoded.append(np.array([[2]],np.float32))
    r,_=evaluate(f,snap,m,req_for(m,f),tmp_path/'evaluation')
    assert r['execution_valid'] and r['cases_passed']==2


def test_isolation_missing_capability_never_falls_back(tmp_path,monkeypatch):
    monkeypatch.setattr(isolation.shutil,'which',lambda name:None)
    with pytest.raises(isolation.IsolationUnavailable):isolation.command(sys.prefix,tmp_path,tmp_path,tmp_path,__file__)


def test_ipc_rejects_identity_truncation_and_length(tmp_path):
    # CPU protocol parser test; this process is not a namespace test.
    for i,payload in enumerate([struct.pack('!I',2**20),struct.pack('!I',20)+b'{}',
                              struct.pack('!I',len(b'{"token":"wrong"}'))+b'{"token":"wrong"}']):
        w=isolation.Worker([sys.executable,'-c',f'import os;os.write(1,{payload!r})'],tmp_path/str(i),timeout=2)
        try:
            with pytest.raises(isolation.ProtocolError):w.receive('expected')
        finally:w.close()


def test_mock_helper_must_disappear_before_exit_is_eligible(tmp_path,monkeypatch):
    w=isolation.Worker([sys.executable,'-c','import time;time.sleep(.1)'],tmp_path/'log',timeout=3)
    original=Path.read_text;states=iter(['R','R',None])
    def read(path,*args,**kwargs):
        if str(path)==f'/proc/{w.process.pid}/task/{w.process.pid}/children':return '999999999'
        if str(path)=='/proc/999999999/task/999999999/children':return ''
        if str(path)=='/proc/999999999/stat':
            state=next(states,None)
            if state is None:raise FileNotFoundError
            return f'999999999 (synthetic helper) {state} 0'
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',read)
    result=w.close()
    assert len(result['cleanup_observations'])==3
    assert result['cleanup_observations'][0]['live_pids']==[999999999]
    assert not result['live_observed_descendants_after_cleanup'] and result['output_pipe_closed']
