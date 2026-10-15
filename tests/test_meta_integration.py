"""M7: real upstream workflow, explicit CPU mock vs real namespace evidence."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from c1c2_prototype import meta_integration as meta
from c1c2_prototype.agent_protocol import Budget,request
from c1c2_prototype.spec import ROOT,digest_bytes,digest_json
from c1c2_prototype.gpu_agent import validate_gate,namespace_command,gpu_identity


def bootstrap(tmp_path,monkeypatch):
    # Production coordinator is a fresh exec. Unit tests reproduce that import
    # boundary rather than stacking instrumentation closures across test cases.
    for name in list(sys.modules):
        if name=='utils' or name.startswith('utils.providers') or name.startswith('triton_kernel_agent'):
            monkeypatch.delitem(sys.modules,name,raising=False)
    monkeypatch.syspath_prepend(str(meta.UPSTREAM))
    path=ROOT/'src/c1c2_prototype/meta_agent_bootstrap.py'
    spec=importlib.util.spec_from_file_location('standalone_meta_bootstrap',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module,'WORK',tmp_path)
    return module


def test_upstream_originals_patch_and_fixed_identity():
    result=meta.verify_upstream()
    assert result['commit']==meta.COMMIT and len(result['patch_sha256'])==64


def test_configuration_disallows_api_and_implicit_fallback(tmp_path):
    value=meta.configuration();value['provider']='real'
    path=tmp_path/'config.json';path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='Mock'):meta.configuration(path)
    value['provider']='mock';value['base_url']='https://example.invalid'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):meta.configuration(path)


def test_actual_upstream_manager_refines_with_mock_verifier(tmp_path,monkeypatch):
    """Real upstream processes/history; evaluator responses mocked in this unit test."""
    m=bootstrap(tmp_path,monkeypatch)
    def mock_rpc(message):
        if message['kind']=='generation_gate':return {'allowed':True}
        source=message['files']['entry.py']
        category='build_error' if 'def broken(' in source else ('incorrect_numerical' if 'Y[:]=1000' in source else None)
        return {'feedback':{'execution_valid':category is None,'correctness':'pass' if category is None else 'fail',
            'failure_category':category,'compressed_admission':'unknown'}}
    monkeypatch.setattr(m,'rpc',mock_rpc)
    Agent=m.install(meta.configuration())
    agent=Agent(num_workers=1,max_rounds=7,model_name='scripted-cpu-v1',log_dir=str(tmp_path/'logs'))
    try:result=agent.generate_kernel('public Candidate class',test_code='public tests',generate_default_test=False)
    finally:agent.cleanup()
    assert result['success'] and result['rounds']==3
    calls=[json.loads(v) for v in (tmp_path/'calls.jsonl').read_text().splitlines()]
    assert sum(c['event']=='AdaptedWorker._refine_kernel' for c in calls)==2
    assert any(c['event']=='worker_process' for c in calls)
    prompts=[c['messages'][-1]['content'] for c in calls if c['event']=='MockProvider.get_response']
    assert 'build_error' in prompts[1] and 'incorrect_numerical' in prompts[2] and 'PREVIOUS ATTEMPTS' in prompts[2]
    round_files=sorted((tmp_path/'logs').glob('session_*/workers/worker_0/round_*.json'))
    assert len(round_files)==3 and json.loads(round_files[-1].read_text())['success']


def test_provider_failure_propagates_without_builtin_mock(tmp_path,monkeypatch):
    m=bootstrap(tmp_path,monkeypatch);monkeypatch.setattr(m,'rpc',lambda m:{'allowed':True})
    Agent=m.install(meta.configuration(scenario='provider_failure'))
    a=Agent(num_workers=1,max_rounds=7,model_name='scripted-cpu-v1',log_dir=str(tmp_path/'logs'))
    try:
        with pytest.raises(RuntimeError,match='unavailable'):
            a.generate_kernel('public',test_code='visible',generate_default_test=False)
    finally:a.cleanup()
    assert not any('seed_' in p.name for p in (tmp_path/'logs').rglob('*.py'))


def test_generation_gate_persists_exhaustion_and_interruption(tmp_path):
    b=Budget(tmp_path/'budget.json','t');b.start()
    req=request('t','a','C1','s','e','v');b.reserve(req)
    with pytest.raises(ValueError,match='unsettled'):meta.generation_gate(Budget(b.path,'t'))
    b.settle('a',cpu_wall=0,gpu_wall=0,outcome='build_error')
    for i in range(6):
        r=request('t',str(i),'C1','s','e','v');b.reserve(r);b.settle(str(i),cpu_wall=0,gpu_wall=0,outcome='failed')
    with pytest.raises(ValueError,match='budget'):meta.generation_gate(Budget(b.path,'t'))


def test_real_parent_process_exit_leaves_reservation_blocking_restart(tmp_path):
    ledger=tmp_path/'interrupted.json'
    program='''import os,sys
from c1c2_prototype.agent_protocol import Budget,request
b=Budget(sys.argv[1],'interrupted-parent');b.start()
b.reserve(request('interrupted-parent','attempt-0','C1','source','runtime','evaluator'))
os._exit(17)
'''
    r=subprocess.run([sys.executable,'-c',program,str(ledger)],env={
        'PATH':os.defpath,'PYTHONPATH':str(ROOT/'src')},capture_output=True,timeout=15)
    assert r.returncode==17
    before=ledger.read_bytes();entry=json.loads(before)['attempts'][0]
    assert entry['status']=='reserved' and entry['gpu_worker_wall_seconds'] is None
    with pytest.raises(ValueError,match='unsettled'):meta.generation_gate(Budget(ledger,'interrupted-parent'))
    assert ledger.read_bytes()==before


@pytest.mark.parametrize('path',['../outside.py','/tmp/entry.py','./entry.py','a/../../entry.py','entry\\x.py','.', ''])
def test_broker_submission_never_accepts_agent_paths(tmp_path,path):
    with pytest.raises(ValueError):meta.materialize({'files':{path:'pass'},'entrypoint':'entry:Candidate'},tmp_path/'proposal')


def test_broker_multifile_identity_covers_helper_and_compile_config(tmp_path):
    m={'files':{'entry.py':'class Candidate: pass','helper.py':'v=1'},'entrypoint':'entry:Candidate'}
    first=meta.materialize(m,tmp_path/'a')
    m['files']['helper.py']='v=2';second=meta.materialize(m,tmp_path/'b')
    assert first['sha256']!=second['sha256']
    m['compile_config']={'tile':16};assert meta.materialize(m,tmp_path/'c')['sha256']!=second['sha256']


def options(**kwargs):
    values=dict(execute_gpu=True,gpu_uuid='GPU-'+'00000000-0000-0000-0000-000000000000',allocation_note='explicit scope',
        output=None,ledger=None,receipt=None,device_manifest=None)
    return SimpleNamespace(**(values|kwargs))


def test_gpu_default_does_not_import_cuda_query_devices_or_use_ssh(monkeypatch):
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:pytest.fail('must not query or execute'))
    assert validate_gate(options(execute_gpu=False),{})['status']=='prepared_only'
    from c1c2_prototype import gpu_agent
    monkeypatch.setattr(sys,'argv',['gpu_agent'])
    assert gpu_agent.main()==0


@pytest.mark.parametrize('missing',['gpu_uuid','allocation_note','output','ledger','receipt','device_manifest'])
def test_gpu_missing_parameters_fail_before_cuda(tmp_path,missing):
    a=options(output=tmp_path/'new',ledger=tmp_path/'ledger',receipt=tmp_path/'receipt',device_manifest=tmp_path/'devices')
    setattr(a,missing,None)
    with pytest.raises(ValueError):validate_gate(a,{})


def test_gpu_caller_booleans_or_unknown_evidence_do_not_qualify(tmp_path):
    path=tmp_path/'receipt';path.write_text(json.dumps({'scope':{},'checks':{'namespace':True}}))
    a=options(output=tmp_path/'new',ledger=tmp_path/'ledger',receipt=path,device_manifest=tmp_path/'devices')
    with pytest.raises(Exception,match='incomplete'):validate_gate(a,{})
    entries={k:{'status':'unknown','evidence':[]} for k in
        ['namespace','inputs_only','device_mapping','native_execution_policy','resource_limits']}
    path.write_text(json.dumps({'scope':{},'checks':entries}))
    with pytest.raises(Exception,match='not reviewed'):validate_gate(a,{})


def test_gpu_identity_changes_with_runtime_device_and_source():
    a=gpu_identity({'sha256':'s'},{'sha256':'r'},{'profile':1},'GPU-one')
    b=gpu_identity({'sha256':'s'},{'sha256':'r'},{'profile':1},'GPU-two')
    assert a['sha256']!=b['sha256']
    assert gpu_identity({'sha256':'s2'},{'sha256':'r'},{'profile':1},'GPU-one')['sha256']!=a['sha256']


@pytest.mark.parametrize('cleanup_clear',[True,False])
def test_cpu_mock_gpu_parent_keeps_accounting_and_unknown_metrics(tmp_path,monkeypatch,cleanup_clear):
    """CPU simulation of parent control only; no Torch/CUDA/device execution."""
    import numpy as np
    from c1c2_prototype import gpu_agent,isolation
    from c1c2_prototype.fixtures import group_witness
    from c1c2_prototype.submission import snapshot
    source=tmp_path/'source';source.mkdir();(source/'entry.py').write_text('class Candidate: pass')
    manifest=snapshot(source,tmp_path/'snapshot','entry:Candidate')
    devices={'device_node':'/dev/nvidia0'};device_file=tmp_path/'devices';device_file.write_text(json.dumps(devices))
    receipt=tmp_path/'receipt';receipt.write_text(json.dumps({'device_manifest_sha256':digest_json(devices)}))
    a=options(output=tmp_path/'evaluation',ledger=tmp_path/'ledger',receipt=receipt,device_manifest=device_file)
    a.profile=ROOT/'configs/h100_agent_smoke_m7.json';a.attempt='cpu-mock'
    monkeypatch.setattr(gpu_agent,'validate_gate',lambda *args:None)
    monkeypatch.setattr(gpu_agent,'namespace_command',lambda m,r,s,p,d,u:[str(d)])
    observations=[]
    def observe(*args):
        observations.append(True)
        if len(observations)>1 and not cleanup_clear:raise isolation.IsolationUnavailable('synthetic cleanup unknown')
        return {'device_minor':0,'historical_utilization_percent':0,'clear_context_and_memory':True}
    monkeypatch.setattr(gpu_agent,'resource_snapshot',observe)
    class FakeWorker:
        def __init__(self,args,*other,**kw):self.data=Path(args[0]);self.process=SimpleNamespace(args=args);self.first=True
        def send(self,message):
            self.message=message
            if message['kind']=='prepare':assert not (self.data/'A.bin').exists()
            if message['kind']=='run':
                np.array([[3*(message['call_index']+1)]],np.float32).tofile(self.data/'Y.bin')
        def receive(self,token,status=None):
            if status=='initialized':return {'status':'initialized'}
            return {'status':{'prepare':'prepared','run':'output','release':'released'}[self.message['kind']],
                    'call_index':self.message.get('call_index')}
        def close(self):return {'returncode':0,'timeout':False,'unexpected_trailing_data':False,
            'live_observed_descendants_after_cleanup':[],'output_pipe_closed':True,'wall_seconds':1.0}
    monkeypatch.setattr(isolation,'Worker',FakeWorker)
    result=gpu_agent.evaluate_gpu(group_witness(True),tmp_path/'snapshot',manifest,a)
    assert result['correctness']=='pass'
    assert result['execution_valid'] is cleanup_clear
    assert result['performance_eligibility']=='NOT_VALIDATED'
    assert all(m['value'] is None for m in result['metrics'].values())
    assert result['cases'][0]['device_immutability']['status']=='not_checked'
    entry=json.loads(a.ledger.read_text())['attempts'][0]
    assert entry['status']==('settled' if cleanup_clear else 'reserved')
    assert entry['gpu_worker_wall_seconds']==(1.0 if cleanup_clear else None)


@pytest.mark.skipif(os.environ.get('M7_REAL_ISOLATION')!='1',reason='actual M7 namespace integration opt-in; not a pass')
@pytest.mark.parametrize('scenario',['normal','provider_failure','budget_exhausted','interrupted'])
def test_real_namespace_meta_workflow_and_stops(tmp_path,scenario):
    runtime=Path(os.environ['M7_AGENT_RUNTIME'])
    r=meta.run(tmp_path/scenario,runtime,scenario=scenario)
    assert r['coordinator_boundary_passed']
    if scenario=='normal':
        assert r['status']=='pass' and len(r['attempts'])==4
        assert r['required_upstream_calls_observed']
        assert r['attempts'][-1]['submission_sha256']==r['attempts'][-2]['submission_sha256']
        assert all(a['feedback']['compressed_admission']=='unknown' for a in r['attempts'])
        recorded=json.loads((tmp_path/scenario/'identity.json').read_text())
        assert recorded['config_sha256']==digest_json(recorded['config'])
        assert all(recorded['integration_sha256'][:16] in a['request']['attempt_id'] for a in r['attempts'])
        generation=next(c for c in r['calls'] if c['event']=='MockProvider.get_response')
        prompt=generation['messages'][-1]['content']
        assert (ROOT/'contracts/c1_c2_semantic_contract_v0.1.md').read_text() in prompt
    else:
        assert r['status']!='pass' and not r['attempts']
        assert not (tmp_path/scenario/'evaluation-0').exists()
        if scenario in ('budget_exhausted','interrupted'):assert r['terminal']=='request_rejected'
    assert not r['coordinator_exit']['live_observed_descendants_after_cleanup']
