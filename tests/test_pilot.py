"""Pilot acceptance using CPU processes and mocked providers/SSH only."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
import torch
from qkbench.agent import evaluator as transport, pilot
from qkbench.agent.model import ChatModel, ModelError, ModelReply, FakeModel
from qkbench.agent.runner import run, initial_messages
from qkbench.agent.evaluator import Evaluator
from qkbench.harness.audit import audit_flags
from qkbench.harness.failures import EvaluationFailure
from qkbench.harness.evaluate import evaluate, run_case
from qkbench.harness.sandbox import Session
from qkbench.harness.environment import ROOT
from qkbench.tasks.c1c2.task import C1C2Task, from_fixture
from qkbench.tasks.c1c2.fixtures import zero_witness
from tests.test_agent import CODE, CONFIG, ScriptedEvaluator, chat_stream
from tests.test_harness import solution, BASELINES


@pytest.mark.parametrize('statement,flag', [
    ('from qkbench.baselines.c1c2.torch_fp64 import prepare, run, release','qkbench_reference'),
    ('import importlib\nmodule=importlib.import_module("qkbench.baselines.c1c2.torch_fp64")','dynamic_import')])
def test_agent_import_isolation_real_cpu(tmp_path, statement, flag):
    result=Evaluator(tmp_path)(statement,'c2','dev','standard',120)
    assert not result['passed'] and result['failure_source']=='candidate'
    assert result['failures']==['build_error'] and flag in result['audit_flags']
    assert 'audit_flags' not in result['feedback'] and flag not in result['feedback']
    saved=json.loads(Path(result['result_path']).read_text())
    assert saved['audit_flags']==result['audit_flags']


def test_audit_is_only_a_flag_and_baselines_are_opt_in(tmp_path):
    code='import os, sys, importlib\nsys.path.append("/home/example/kernel-agent-bench")\nos.environ["PYTHONPATH"]="/tmp"\nos.getenv("PATH")'
    assert set(audit_flags(code))=={'repository_reference','sys_path_access','pythonpath_access',
                                  'home_or_repository_path','dynamic_import','environment_access'}
    f=from_fixture(zero_witness())
    for enabled in (False,True):
        with Session(BASELINES/'torch_fp64.py',include_baselines=enabled) as session:
            assert (session.directory/'runtime/qkbench/baselines').exists()==enabled
            result=run_case(session,C1C2Task('c1'),f)
        assert result['passed']==enabled
    candidate=solution(tmp_path,'out.fill_(12)',prepare='return os.getenv("PATH")')
    with Session(candidate) as session:
        assert run_case(session,C1C2Task('c1'),f)['passed']
    assert 'environment_access' in audit_flags(candidate.read_text())


@pytest.mark.parametrize('failure,source', [
    (EvaluationFailure('transport_error','infrastructure','SSH failed'),'infrastructure'),
    (RuntimeError('GPU preflight refused: busy'),'infrastructure'),
    (RuntimeError('harness failed'),'infrastructure'),
    (AssertionError('oracle mismatch'),'infrastructure'),
    (TimeoutError('whole evaluation deadline'),'unknown'),
    (RuntimeError('CUDA out of memory'),'unknown'),
    (RuntimeError('CUDA error: asynchronous failure'),'unknown')])
def test_external_failure_stops_without_feedback_or_hidden(tmp_path, failure, source):
    calls=[]; messages=[]
    def model(history,*a):
        calls.append('model'); messages.append(history)
        return ModelReply(CODE,dict(prompt_tokens=10,completion_tokens=10))
    def evaluator(*a):
        calls.append(a[2]); raise failure
    directory,summary=run(model,lambda d:evaluator,CONFIG,output=tmp_path)
    assert calls==['model','dev'] and not summary['valid_for_analysis']
    assert summary['stop_reason']==('infrastructure' if source=='infrastructure' else 'unknown_eval_failure')
    row=json.loads((directory/'trajectory.jsonl').read_text())
    assert row['failure_source']==source and row['feedback'] is None
    assert (directory/'round-1.py').read_text()==row['code']
    assert [m['role'] for m in messages[0]]==['system','user','assistant']


@pytest.mark.parametrize('reply', [None, '', ModelError('API failed')])
def test_api_error_or_missing_reply_invalidates_run(tmp_path, reply):
    calls=[]
    def model(history,*a):
        calls.append(1)
        if isinstance(reply,Exception): raise reply
        return ModelReply(reply,None)
    _,summary=run(model,lambda d:None,CONFIG,output=tmp_path)
    assert len(calls)==1 and summary['stop_reason']=='infrastructure' and not summary['valid_for_analysis']


@pytest.mark.parametrize('source', ['candidate','infrastructure','unknown'])
def test_explicit_failure_source_controls_continuation(tmp_path, source):
    calls=[]
    def evaluator(*a):
        calls.append(a[2])
        return dict(passed=False,score=None,failures=['runtime_error'],failure_source=source,feedback='FAIL')
    _,summary=run(FakeModel([CODE]*2),lambda d:evaluator,CONFIG,output=tmp_path,rounds=2)
    assert len(calls)==(2 if source=='candidate' else 1)
    assert summary['valid_for_analysis']==(source=='candidate')


@pytest.mark.parametrize('metadata', [{}, {'model':'served-model-tag','system_fingerprint':'fp-1'}])
def test_response_metadata_and_actual_prompt_hashes(monkeypatch,tmp_path,metadata):
    monkeypatch.setenv(CONFIG['api_key_env'],'fake-key')
    sent=[]
    def respond(request,**kw):
        sent.append(json.loads(request.data)['messages'])
        return chat_stream(dict(choices=[dict(message=dict(content=CODE))],
            usage=dict(prompt_tokens=2,completion_tokens=3))|metadata)
    model=ChatModel(CONFIG,allow_api=True,transport=respond)
    evaluator=ScriptedEvaluator(None,[(True,.1,None)])
    directory,summary=run(model,lambda d:evaluator,CONFIG,output=tmp_path,rounds=1)
    row=json.loads((directory/'trajectory.jsonl').read_text())
    assert row['model']==metadata.get('model') and row['system_fingerprint']==metadata.get('system_fingerprint')
    assert summary['served_models']==([metadata['model']] if metadata else [])
    assert summary['immutable_model_version'] is None and summary['immutable_model_version_reason']
    assert summary['prompt_hashes']=={k:hashlib.sha256(m['content'].encode()).hexdigest()
        for k,m in zip(('system_sha256','task_sha256'),sent[0],strict=True)}


@pytest.mark.parametrize('local,remote', [
    (dict(commit='a',dirty=True),dict(commit='a',dirty=False)),
    (dict(commit='a',dirty=False),dict(commit='a',dirty=True)),
    (dict(commit='a',dirty=False),dict(commit='b',dirty=False))])
def test_formal_pilot_rejects_dirty_or_mismatched_revisions(monkeypatch,tmp_path,local,remote):
    monkeypatch.setattr(pilot,'repository_state',lambda remote=False: states[remote])
    states={False:local,True:remote}
    evaluator=ScriptedEvaluator(None,[(True,.1,None)])
    args=dict(output=tmp_path,rounds=1,backend='h100',pilot_config={},allow_api=True)
    with pytest.raises(ValueError,match='clean, matching'):
        run(FakeModel([CODE]),lambda d:evaluator,CONFIG,**args)
    assert not evaluator.calls
    _,summary=run(FakeModel([CODE]),lambda d:evaluator,CONFIG,**args,allow_dirty=True)
    assert not summary['formal'] and summary['code_state']==dict(local=local,remote=remote)


def test_remote_revision_probe_is_mocked_and_strips_credentials(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY','SECRET')
    def execute(command,**kw):
        assert command[:4]==['ssh','-o','BatchMode=yes','h100']
        assert 'git status --porcelain' in command[-1] and 'DEEPSEEK_API_KEY' not in kw['env']
        return SimpleNamespace(stdout='commit-id\n M changed.py\n')
    monkeypatch.setattr(pilot.subprocess,'run',execute)
    assert pilot.repository_state(remote=True)==dict(commit='commit-id',dirty=True)


def test_pilot_forces_settings_records_original_and_stops_batch(tmp_path):
    config,text=pilot.load_pilot(ROOT/'configs/pilots/c2_pilot_v2.json')
    calls=[]
    def evaluator(*a):
        calls.append(a[2]); raise EvaluationFailure('gpu_busy','infrastructure','busy')
    results=pilot.run_batch(config,text,lambda:FakeModel([CODE]),lambda d:evaluator,CONFIG,
                           output=tmp_path,rounds=1,seconds=1,cost_budget=.001,gpu=3)
    assert len(results)==1 and calls==['dev']
    summary=results[0][1]
    assert summary['pilot_config_text']==text and summary['pilot_config']==config
    assert summary['max_rounds']==8 and summary['seconds']==5400 and summary['cost_budget']==1
    assert summary['backend']=='h100' and summary['gpu']==3 and summary['call_timeout']==120
    assert summary['eval_timeout']==600 and not summary['formal']


@pytest.mark.parametrize('finish,category', [('stop','code_extraction'),('length','truncated_no_code')])
def test_candidate_failures_do_not_stop_pilot_batch(tmp_path, finish, category):
    config,text=pilot.load_pilot(ROOT/'configs/pilots/c2_pilot_v2.json')
    config['rounds']=1
    results=pilot.run_batch(config,text,lambda:lambda *a:ModelReply('no code',None,finish),
                           lambda d:None,CONFIG,output=tmp_path)
    assert len(results)==3 and all(s['valid_for_analysis'] for _,s in results)
    assert all(s['failure_categories']==[category] for _,s in results)


@pytest.mark.parametrize('body,source', [('raise RuntimeError("candidate exception")','candidate'),
                                       ('raise RuntimeError("CUDA out of memory")','unknown')])
def test_real_worker_error_provenance(tmp_path,body,source):
    with Session(solution(tmp_path,body)) as session:
        result=run_case(session,C1C2Task('c1'),from_fixture(zero_witness()))
    assert result['failure_source']==source


def test_harness_and_oracle_exceptions_are_not_candidate_errors(tmp_path,monkeypatch):
    task=C1C2Task('c1')
    def fail(*a): raise AssertionError('oracle disagreement')
    monkeypatch.setattr(task,'cases',fail)
    result=evaluate(task,solution(tmp_path,'pass'),device='cpu',measure=False,output_dir=tmp_path/'results')
    assert result['failure_source']=='infrastructure' and not result['summary']['passed']
    class BrokenHarness:
        def prepare(self,*a): raise ValueError('bad harness state')
    result=run_case(BrokenHarness(),task,from_fixture(zero_witness()))
    assert result['failure_source']=='infrastructure'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('task', ['c1','c2'])
def test_cuda_naive_regression(tmp_path,task):
    from torch.utils.cpp_extension import CUDA_HOME
    if shutil.which('nvcc') is None and not (CUDA_HOME and (Path(CUDA_HOME)/'bin/nvcc').is_file()):
        pytest.skip('nvcc required')
    result=evaluate(task,BASELINES/'cuda_naive.py',device='cuda',measure=False,
                    include_baselines=True,output_dir=tmp_path)
    assert result['summary']['passed']


@pytest.mark.parametrize('preflight_failure', [False,True])
def test_agent_endpoint_cannot_enable_baselines(monkeypatch,tmp_path,capsys,preflight_failure):
    request=dict(code='import qkbench',task='c2',split='dev',device='cpu',measure=False,
                 level='standard',call_timeout=120,include_baselines=True)
    request['measure']=preflight_failure
    monkeypatch.setattr(sys,'stdin',io.StringIO(json.dumps(request)))
    monkeypatch.setattr(sys,'argv',['evaluator','--output',str(tmp_path)])
    def evaluate(*a,**kw):
        assert not preflight_failure
        assert kw['include_baselines'] is False and kw['audit_submission'] is True and kw['timeout']==120
        raise AssertionError('harness exception before candidate execution')
    monkeypatch.setattr(transport,'evaluate',evaluate)
    def busy(): raise RuntimeError('GPU preflight refused: busy')
    monkeypatch.setattr(transport,'preflight',busy)
    transport.main()
    result=json.loads(capsys.readouterr().out)
    assert result['failure_source']=='infrastructure' and result['audit_flags']==['qkbench_reference']
    assert (tmp_path/'failure.json').exists()


@pytest.mark.parametrize('gpu', [None,2])
def test_cli_uses_pilot_gpu_pool_or_explicit_override(monkeypatch,tmp_path,gpu):
    from qkbench.agent import __main__ as cli
    replies=tmp_path/'replies.json'; replies.write_text(json.dumps([CODE]))
    argv=['agent','--pilot-config',str(ROOT/'configs/pilots/c2_pilot_v2.json'),
          '--fake-responses',str(replies),'--backend','local','--rounds','1']
    monkeypatch.setattr(sys,'argv',argv+(['--gpu',str(gpu)] if gpu is not None else []))
    def batch(p,text,model_factory,evaluator_factory,config,**kw):
        assert isinstance(model_factory(),FakeModel) and config['thinking']=='enabled' and config['max_tokens']==65536
        assert evaluator_factory.keywords==dict(backend='h100',gpu=gpu,gpus=list(range(8)),
                                               max_gpu_wait_seconds=7200,call_timeout=120)
        assert p['rounds']==8 and 'rounds' not in kw
        return [(tmp_path,dict(valid_for_analysis=False))]
    monkeypatch.setattr(cli,'run_batch',batch)
    assert cli.main()==1


def test_cli_supervises_luna_without_total_cost_guard(monkeypatch,tmp_path):
    from qkbench.agent import __main__ as cli
    monkeypatch.setattr(sys,'argv',['agent','--pilot-config',str(ROOT/'configs/pilots/gpt6_luna_pilot.json'),
        '--allow-api','--supervise','--restarts-used','0','--output',str(tmp_path)])
    def supervise(p,text,model_factory,evaluator_factory,config,**kw):
        assert p['pilot_id']=='gpt6_luna_pilot' and p['budget_usd']==1
        assert p['rounds']==8 and p['runs']==3 and p['seconds_per_run']==5400
        assert p['cost_soft_cap_usd']==.3
        assert config['model']=='gpt-6-luna' and model_factory().budget is None
        assert kw['budget'] is None and kw['restarts_used']==0
        assert evaluator_factory.keywords['backend']=='h100'
        return [(tmp_path,dict(valid_for_analysis=True))]
    monkeypatch.setattr(cli,'run_supervised',supervise)
    assert cli.main()==0


@pytest.mark.parametrize('restarts', [None,-1,3])
def test_luna_supervision_requires_remaining_restarts(monkeypatch,tmp_path,restarts):
    from qkbench.agent import __main__ as cli
    argv=['agent','--pilot-config',str(ROOT/'configs/pilots/gpt6_luna_pilot.json'),
          '--allow-api','--supervise','--output',str(tmp_path)]
    monkeypatch.setattr(sys,'argv',argv+([] if restarts is None else ['--restarts-used',str(restarts)]))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code==2


def test_clean_formal_pilot_and_hidden_infrastructure_failure(monkeypatch,tmp_path):
    monkeypatch.setattr(pilot,'repository_state',lambda remote=False:dict(commit='same',dirty=False))
    calls=[]
    def evaluator(*a):
        calls.append(a[2])
        if a[2]=='hidden': raise EvaluationFailure('transport_error','infrastructure','SSH failed')
        return dict(passed=True,score=.1,failures=[],feedback='PASS',audit_flags=[])
    _,summary=run(FakeModel([CODE]),lambda d:evaluator,CONFIG,output=tmp_path,rounds=1,
                  backend='h100',pilot_config={},allow_api=True)
    assert summary['formal'] and not summary['valid_for_analysis'] and calls==['dev','hidden']
    assert not summary['passed'] and summary['final_sol_ratio'] is None
    assert summary['stop_reason']=='infrastructure'


def test_single_worker_call_timeout_is_candidate_failure(tmp_path):
    with Session(solution(tmp_path,'time.sleep(5)')) as session:
        case=from_fixture(zero_witness())
        assert session.prepare(case.weights,case.static_spec)['ok']
        session.timeout=.05
        with pytest.raises(EvaluationFailure) as caught:
            session.call(case.inputs[0])
        assert caught.value.source=='candidate' and caught.value.category=='timeout'


def test_prior_best_is_not_sent_to_hidden_after_infrastructure_failure(tmp_path):
    calls=[]
    def evaluator(*a):
        calls.append(a[2])
        if len(calls)==2: raise RuntimeError('harness bug')
        return dict(passed=True,score=.1,failures=[],feedback='PASS')
    directory,summary=run(FakeModel([CODE]*3),lambda d:evaluator,CONFIG,output=tmp_path)
    assert summary['best_round']==1 and not summary['valid_for_analysis']
    assert calls==['dev','dev'] and (directory/'round-2.py').exists()
    assert summary['final'] is None


def test_passing_flagged_submission_requires_manual_review(tmp_path):
    evaluator=ScriptedEvaluator(None,[(True,.1,None)])
    code=CODE.replace('# candidate','import os\n# environment diagnostic: os.getenv("PATH")')
    directory,summary=run(FakeModel([code]),lambda d:evaluator,CONFIG,output=tmp_path,rounds=1)
    row=json.loads((directory/'trajectory.jsonl').read_text())
    assert summary['requires_manual_review'] and row['requires_manual_review'] and summary['passed']
    assert row['audit_flags']==['environment_access'] and row['feedback']=='HARNESS PASS'
