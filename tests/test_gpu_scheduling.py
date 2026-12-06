"""GPU availability, paused deadlines and contended timing; mock SSH/CUDA only."""
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import sys
import pytest
from qkbench.agent import evaluator as ev, pilot
from qkbench.agent.model import FakeModel
from qkbench.agent.runner import run
from qkbench.harness import gpu_state as gs
from qkbench.harness.failures import EvaluationFailure
from qkbench.harness.environment import ROOT
from tests.test_agent import CODE, CONFIG


def state(gpu=0, **extra):
    return dict(gpu=gpu,process_count=0,gpu_utilization_percent=0,memory_used_mib=0)|extra


class Clock:
    def __init__(self): self.now=0.; self.sleeps=[]
    def __call__(self): return self.now
    def sleep(self, seconds): self.sleeps.append(seconds); self.now+=seconds


def setup(monkeypatch, tmp_path, observations, **options):
    clock=Clock()
    monkeypatch.setattr(ev.time,'monotonic',clock)
    monkeypatch.setattr(ev.time,'sleep',clock.sleep)
    observations=iter(observations)
    evaluator=ev.Evaluator(tmp_path,backend='h100',**options)
    monkeypatch.setattr(evaluator,'_inventory',lambda:next(observations))
    calls=[]
    def evaluate(code,task,split,level,timeout,gpu,waited):
        calls.append((split,timeout,gpu,waited)); clock.now+=2
        return dict(passed=True,score=.1,sol_ratios=[.1],failures=[],feedback='ORIGINAL FEEDBACK',
                    gpu=gpu,gpu_wait_seconds=waited,gpu_state=dict(before=state(gpu),after=state(gpu)),
                    measurement_contended=False)
    monkeypatch.setattr(evaluator,'_evaluate',evaluate)
    return evaluator,clock,calls


def test_inventory_needs_no_cuda_and_drops_identifiers(monkeypatch):
    monkeypatch.setattr(gs.torch.cuda,'get_device_properties',lambda *a:pytest.fail('No CUDA in inventory'))
    def gpu(processes,util,memory):
        return f'<gpu><uuid>GPU-private</uuid><processes>{processes}</processes><utilization><gpu_util>{util}</gpu_util></utilization><fb_memory_usage><used>{memory}</used></fb_memory_usage></gpu>'
    xml='<nvidia_smi_log>'+gpu('<process_info><type>G</type></process_info>','0 %','0 MiB')+gpu('','0 %','16 MiB')+gpu('N/A','0 %','0 MiB')+'</nvidia_smi_log>'
    observations=gs.inventory(xml)
    assert [gs.idle(s) for s in observations]==[False,True,False]
    assert 'private' not in json.dumps(observations)


@pytest.mark.parametrize('busy', [dict(process_count=1),dict(gpu_utilization_percent=1),
    dict(memory_used_mib=17),dict(memory_used_mib=None),dict(process_count=None)])
def test_first_idle_in_configured_order_is_selected(monkeypatch,tmp_path,busy):
    evaluator,clock,calls=setup(monkeypatch,tmp_path,[[state(0,**busy),state(1),state(2)]],gpus=[0,2,1])
    result=evaluator(CODE,'c2','dev','standard',10)
    assert calls==[('dev',10,2,0)] and not clock.sleeps
    assert result['gpu_state']['selection']['gpu']==2 and evaluator.gpu_wait_seconds==0


def test_busy_pool_waits_then_reselects_on_each_evaluation(monkeypatch,tmp_path):
    busy=[state(0,process_count=1),state(1,memory_used_mib=50000)]
    evaluator,clock,calls=setup(monkeypatch,tmp_path,[busy,[busy[0],state(1)],[state(0),state(1)]],gpus=[0,1])
    first=evaluator(CODE,'c2','dev','standard',10)
    second=evaluator(CODE,'c2','hidden','standard',10)
    assert clock.sleeps==[300] and calls==[('dev',10,1,300),('hidden',10,0,0)]
    assert first['gpu_wait_seconds']==300 and second['gpu_wait_seconds']==0 and evaluator.gpu_wait_seconds==300


@pytest.mark.parametrize('gpu,wait', [(None,600),(0,0)])
def test_wait_timeout_and_single_card_override(monkeypatch,tmp_path,gpu,wait):
    busy=[state(0,process_count=1),state(1)]
    evaluator,clock,calls=setup(monkeypatch,tmp_path,[busy]*3,gpu=gpu,gpus=[0],max_gpu_wait_seconds=wait)
    with pytest.raises(EvaluationFailure) as caught: evaluator(CODE,'c2','dev','standard',10)
    assert caught.value.category=='gpu_wait_timeout' and caught.value.source=='infrastructure'
    assert not calls and sum(clock.sleeps)==wait
    assert evaluator.gpu_wait_seconds==evaluator.last_metadata['gpu_wait_seconds']==wait


def test_busy_race_waits_before_any_candidate_execution(monkeypatch,tmp_path):
    evaluator,clock,calls=setup(monkeypatch,tmp_path,[[state(0)],[state(1)]],gpus=[0,1])
    original=evaluator._evaluate
    def race(*args):
        if args[-2]==0:
            clock.now+=1
            return dict(gpu_busy=True)
        return original(*args)
    monkeypatch.setattr(evaluator,'_evaluate',race)
    result=evaluator(CODE,'c2','dev','standard',10)
    assert calls==[('dev',10,1,301)] and clock.sleeps==[300]
    assert result['gpu']==1 and evaluator.gpu_wait_seconds==301


@pytest.mark.parametrize('mode', ['ok','ssh','xml'])
def test_inventory_transport_is_read_only_and_faults_stop(monkeypatch,tmp_path,mode):
    monkeypatch.setenv('DEEPSEEK_API_KEY','SECRET-MARKER')
    calls=[]
    def execute(command,**kw):
        calls.append(command)
        assert command[-1]=='nvidia-smi -q -x' and 'SECRET-MARKER' not in json.dumps(kw)
        if mode=='ssh': raise subprocess.CalledProcessError(255,command)
        return type('Response',(),dict(stdout='<nvidia_smi_log><gpu><processes/><utilization><gpu_util>0 %</gpu_util></utilization><fb_memory_usage><used>0 MiB</used></fb_memory_usage></gpu></nvidia_smi_log>' if mode=='ok' else 'invalid'))()
    monkeypatch.setattr(ev.subprocess,'run',execute)
    evaluator=ev.Evaluator(tmp_path,backend='h100')
    if mode=='ok': assert gs.idle(evaluator._inventory()[0])
    else:
        with pytest.raises(EvaluationFailure) as caught: evaluator._inventory()
        assert caught.value.source=='infrastructure'
    assert len(calls)==1


@pytest.mark.parametrize('hidden_contended', [False,True])
def test_waiting_pauses_run_deadline_and_hidden_wait_is_counted(monkeypatch,tmp_path,hidden_contended):
    busy=[state(0,process_count=1)]
    evaluator,clock,calls=setup(monkeypatch,tmp_path,[busy,[state(0)]]*3,gpus=[0])
    original=evaluator._evaluate
    def evaluate(*args):
        result=original(*args)
        if args[2]=='hidden' and hidden_contended:
            result.update(measurement_contended=True,score=None,sol_ratios=[None])
        return result
    monkeypatch.setattr(evaluator,'_evaluate',evaluate)
    limits=[]
    def model(messages,timeout,tokens):
        limits.append(timeout); clock.now+=1
        return FakeModel([CODE])(messages,timeout,tokens)
    directory,summary=run(model,lambda d:evaluator,CONFIG,output=tmp_path,rounds=2,seconds=9,clock=clock)
    assert limits==[9,6] and [c[1] for c in calls]==[8,5,600]
    assert summary['rounds']==2 and summary['passed'] and summary['valid_for_analysis']
    assert summary['gpu_wait_seconds']==900 and summary['active_elapsed_seconds']==8
    assert summary['elapsed_seconds']==908 and summary['final']['gpu_wait_seconds']==300
    assert summary['measurement_contended_count']==int(hidden_contended)
    assert summary['final_sol_ratio']==(None if hidden_contended else .1)
    rows=[json.loads(line) for line in (directory/'trajectory.jsonl').read_text().splitlines()]
    assert [r['gpu_wait_seconds'] for r in rows]==[300,300] and all(r['gpu']==0 for r in rows)
    assert all(r['feedback']=='ORIGINAL FEEDBACK' for r in rows)


def test_wait_expiry_invalidates_run_without_more_model_calls(monkeypatch,tmp_path):
    evaluator,clock,calls=setup(monkeypatch,tmp_path,[[state(0,process_count=1)]]*3,gpus=[0],max_gpu_wait_seconds=600)
    directory,summary=run(FakeModel([CODE]),lambda d:evaluator,CONFIG,output=tmp_path,clock=clock)
    row=json.loads((directory/'trajectory.jsonl').read_text())
    assert summary['rounds']==1 and summary['stop_reason']=='infrastructure' and not summary['valid_for_analysis']
    assert row['failure_category']=='gpu_wait_timeout' and row['feedback'] is None and not calls
    assert row['gpu_wait_seconds']==summary['gpu_wait_seconds']==600
    assert (directory/'round-1.py').exists()


def test_contended_dev_is_not_ranked_and_no_evaluation_is_repeated(monkeypatch,tmp_path):
    evaluator,clock,calls=setup(monkeypatch,tmp_path,[[state(0)]]*3,gpus=[0])
    original=evaluator._evaluate
    def evaluate(*args):
        result=original(*args)
        if len(calls)==1:
            result.update(score=None,sol_ratios=[None],measurement_contended=True)
        return result
    monkeypatch.setattr(evaluator,'_evaluate',evaluate)
    _,summary=run(FakeModel([CODE]*2),lambda d:evaluator,CONFIG,output=tmp_path,rounds=2,clock=clock)
    assert summary['best_round']==2 and summary['measurement_contended_count']==1
    assert summary['passed'] and summary['valid_for_analysis'] and len(calls)==3


def test_busy_preflight_endpoint_never_runs_candidate(monkeypatch,tmp_path,capsys):
    request=dict(code='code',task='c2',split='dev',device='cuda',measure=True,level='standard',call_timeout=120,gpu=0)
    busy=dict(status='ok',other_compute_processes=1)
    def preflight(): raise gs.GpuBusyError('GPU became busy',busy)
    monkeypatch.setattr(ev,'preflight',preflight)
    monkeypatch.setattr(ev,'snapshot',lambda d:busy)
    monkeypatch.setattr(ev,'evaluate',lambda *a,**kw:pytest.fail('Candidate must not run'))
    monkeypatch.setattr(sys,'stdin',io.StringIO(json.dumps(request)))
    monkeypatch.setattr(sys,'argv',['evaluator','--output',str(tmp_path)])
    ev.main()
    response=json.loads(capsys.readouterr().out)
    assert response['gpu_busy'] and response['gpu_state']==dict(before=busy,after=busy)


@pytest.mark.parametrize('other', [0,1,None])
@pytest.mark.parametrize('passed', [True,False])
def test_endpoint_contention_preserves_correctness_and_public_feedback(monkeypatch,tmp_path,capsys,other,passed):
    request=dict(code='code',task='c2',split='dev',device='cuda',measure=True,level='standard',call_timeout=120,gpu=3,gpu_wait_seconds=300)
    before=dict(status='ok',other_compute_processes=0,memory_used_mib=500)
    after=before|dict(other_compute_processes=other)
    monkeypatch.setattr(ev,'preflight',lambda:dict(before=before,under_load=[]))
    monkeypatch.setattr(ev,'snapshot',lambda d:after)
    failures={} if passed else {'numerical_mismatch':1}
    result=dict(task='c2',split='dev',summary=dict(passed=passed,failure_counts=failures),cases=[],
                workloads=[dict(name='w',shape=[1,1],passed=passed,score_eligible=passed,sol_ratio=.2 if passed else None,
                                timing=dict(gpu={'median_us':12}),failure_category=None if passed else 'numerical_mismatch')],
                environment={},result_path=str(tmp_path/'result.json'),failure_source=None if passed else 'candidate')
    expected_feedback=ev.envelope(result,'standard')['feedback']
    monkeypatch.setattr(ev,'evaluate',lambda *a,**kw:deepcopy(result))
    monkeypatch.setattr(sys,'stdin',io.StringIO(json.dumps(request)))
    monkeypatch.setattr(sys,'argv',['evaluator','--output',str(tmp_path)])
    ev.main()
    response=json.loads(capsys.readouterr().out); saved=json.loads((tmp_path/'result.json').read_text())
    assert response['passed']==saved['summary']['passed']==passed and response['feedback']==expected_feedback
    assert response['failure_source']==result['failure_source']
    assert response['gpu']==3 and response['gpu_wait_seconds']==300
    assert response['gpu_state']==dict(before=before,after=after)
    assert response['measurement_contended']==(None if other is None else other>0)
    if other!=0:
        assert response['score'] is None and response['sol_ratios']==[None]
        assert saved['workloads'][0]['sol_ratio'] is None and not saved['workloads'][0]['score_eligible']
        assert saved['workloads'][0]['raw_sol_ratio']==result['workloads'][0]['sol_ratio']
    elif passed: assert response['score']==pytest.approx(.2)


@pytest.mark.parametrize('field,value', [('gpus',[]),('gpus',[0,0]),('gpus',[True]),('gpus',[-1]),
    ('max_gpu_wait_seconds',-1),('max_gpu_wait_seconds',float('inf')),('max_gpu_wait_seconds',True),
    ('budget_usd',0),('budget_usd',True),('budget_usd',float('inf'))])
def test_pilot_gpu_settings_are_validated(tmp_path,field,value):
    data=json.loads((ROOT/'configs/pilots/c2_pilot_v2.json').read_text()); data[field]=value
    path=tmp_path/'pilot.json'; path.write_text(json.dumps(data))
    with pytest.raises(ValueError): pilot.load_pilot(path)


def test_pilot_gpu_defaults_for_older_configs(tmp_path):
    data=json.loads((ROOT/'configs/pilots/c2_pilot_v2.json').read_text())
    del data['gpus']; del data['max_gpu_wait_seconds']
    path=tmp_path/'pilot.json'; path.write_text(json.dumps(data))
    config,text=pilot.load_pilot(path)
    assert config['gpus']==list(range(8)) and config['max_gpu_wait_seconds']==7200
    assert text==path.read_text()
