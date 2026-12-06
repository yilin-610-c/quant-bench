"""Offline SSE transport, billing and bounded whole-batch recovery tests."""
from http.client import IncompleteRead
import io
import json
import subprocess
from urllib.error import HTTPError, URLError
import pytest
from qkbench.agent import pilot
from qkbench.agent.model import ChatModel, CostBudget, ModelError
from qkbench.agent.runner import run
from tests.test_agent import CONFIG, CODE, ScriptedEvaluator


USAGE = dict(prompt_tokens=10, completion_tokens=20, completion_tokens_details=dict(reasoning_tokens=15))


def chunk(content=None, reasoning=None, finish=None, usage=None):
    return dict(model='served-model', system_fingerprint='fp-test', usage=usage,
                choices=[dict(delta=dict(content=content, reasoning_content=reasoning), finish_reason=finish)])


def stream(chunks, done=True):
    return io.BytesIO((': keep-alive\n\n'+''.join('data: '+json.dumps(c)+'\n\n' for c in chunks)
                       + ('data: [DONE]\n\n' if done else '')).encode())


class BrokenStream(io.BytesIO):
    def __init__(self, error, chunks):
        super().__init__(stream(chunks, done=False).getvalue())
        self.error = error

    def __next__(self):
        try:
            return super().__next__()
        except StopIteration:
            raise self.error


@pytest.mark.parametrize('usage_only', [False, True])
def test_stream_aggregates_reasoning_content_usage_and_metadata(monkeypatch, usage_only):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    bodies=[]
    def respond(request, **kwargs):
        bodies.append(json.loads(request.data))
        chunks=[chunk(reasoning='think '), chunk(reasoning='more', content='ans'), chunk(content='wer')]
        chunks += ([chunk(finish='length'), dict(choices=[], usage=USAGE)] if usage_only else
                   [chunk(finish='length', usage=USAGE)])
        return stream(chunks)
    config=CONFIG | dict(thinking='enabled')
    model=ChatModel(config,allow_api=True,transport=respond)
    reply=model([dict(role='user',content='unchanged')],500,65536)
    assert reply.content=='answer' and model.reasoning_content=='think more'
    assert reply.usage==USAGE and reply.finish_reason=='length'
    assert reply.model=='served-model' and reply.system_fingerprint=='fp-test'
    assert bodies==[dict(model=config['model'],temperature=config['temperature'],
                        messages=[dict(role='user',content='unchanged')],max_tokens=65536,
                        thinking=dict(type='enabled'),stream=True,stream_options=dict(include_usage=True))]


@pytest.mark.parametrize('failure', [IncompleteRead(b'SECRET'), ConnectionResetError('SECRET'),
                                    TimeoutError('SECRET'), URLError('SECRET'), None])
def test_interruption_retries_identical_request_without_extra_round_or_feedback(tmp_path, monkeypatch, failure):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    requests=[]; delays=[]; saved=[]
    def respond(request,**kwargs):
        requests.append(request.data)
        if len(requests)==1:
            partial=[chunk(content='PARTIAL CODE',reasoning='unfinished')]
            return BrokenStream(failure,partial) if failure else stream(partial,done=False)
        saved.extend(json.loads(request.data)['messages'])
        return stream([chunk(content=CODE,reasoning='complete'),chunk(finish='stop',usage=USAGE)])
    model=ChatModel(CONFIG,allow_api=True,transport=respond,sleep=delays.append)
    evaluator=ScriptedEvaluator(None,[(True,.1,None)])
    directory,summary=run(model,lambda d:evaluator,CONFIG,output=tmp_path,rounds=1)
    row=json.loads((directory/'trajectory.jsonl').read_text())
    attempts=[json.loads(l) for l in (directory/'requests.jsonl').read_text().splitlines()]
    assert requests[0]==requests[1] and delays==[30]
    assert 'PARTIAL CODE' not in json.dumps(saved) and summary['rounds']==1 and summary['passed']
    assert [c[2] for c in evaluator.calls]==['dev','hidden'] and row['reasoning_content']=='complete'
    assert (row['reasoning_tokens'],row['answer_tokens'])==(15,5)
    assert attempts[0]['usage'] is None and attempts[1]['usage']==USAGE
    assert summary['estimated_cost'] is None and summary['known_estimated_cost']==pytest.approx(.00005)
    assert summary['cost_note']=='可能有未计入的失败尝试费用' and summary['failed_request_attempt_count']==1
    assert 'SECRET' not in (directory/'requests.jsonl').read_text()


def test_exhaustion_logs_each_attempt_immediately_and_stops(tmp_path,monkeypatch):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    delays=[]
    def respond(*a,**kw): raise IncompleteRead(b'SECRET')
    def sleep(delay):
        delays.append(delay)
        log=next(tmp_path.glob('*/requests.jsonl'))
        assert len(log.read_text().splitlines())==len(delays)
    model=ChatModel(CONFIG,allow_api=True,transport=respond,sleep=sleep)
    directory,summary=run(model,lambda d:None,CONFIG,output=tmp_path,rounds=8)
    assert delays==[30,120] and summary['rounds']==0 and summary['request_attempt_count']==3
    assert summary['stop_reason']=='infrastructure' and not summary['valid_for_analysis']
    assert json.loads((directory/'trajectory.jsonl').read_text())['feedback'] is None


@pytest.mark.parametrize('status', [400,401,403,408,429,500])
def test_http_errors_are_not_transport_retries(monkeypatch,status):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    def respond(*a,**kw): raise HTTPError('https://unused',status,'SECRET',{},None)
    model=ChatModel(CONFIG,allow_api=True,transport=respond,sleep=lambda _:pytest.fail('unexpected retry'))
    with pytest.raises(ModelError,match=f'HTTP {status}'):
        model([],500,32)
    assert len(model.attempts)==1


def test_complete_final_chunk_does_not_retry_missing_done(monkeypatch):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    model=ChatModel(CONFIG,allow_api=True,transport=lambda *a,**kw:BrokenStream(
        IncompleteRead(b''),[chunk(content='answer'),chunk(finish='stop',usage=USAGE)]))
    assert model([],500,32).content=='answer' and len(model.attempts)==1


def test_silent_disconnect_mid_json_retries_twice_then_succeeds(monkeypatch):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    requests=[];delays=[]
    def respond(request,**kw):
        requests.append(request.data)
        if len(requests)<3: return io.BytesIO(b'data: {"choices": [{"delta":')
        return stream([chunk(content='answer'),chunk(finish='stop',usage=USAGE)])
    model=ChatModel(CONFIG,allow_api=True,transport=respond,sleep=delays.append)
    assert model([],500,32).content=='answer'
    assert delays==[30,120] and requests==[requests[0]]*3


def test_malformed_complete_event_is_not_retried(monkeypatch):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    model=ChatModel(CONFIG,allow_api=True,transport=lambda *a,**kw:io.BytesIO(b'data: invalid\n\n'))
    with pytest.raises(ModelError,match='JSONDecodeError'): model([],500,32)
    assert len(model.attempts)==1


def test_backoff_counts_toward_existing_deadline(monkeypatch):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    now=[0.]; timeouts=[]
    def respond(*a,**kw):
        timeouts.append(kw['timeout']);now[0]+=2;raise TimeoutError
    model=ChatModel(CONFIG,allow_api=True,transport=respond,clock=lambda:now[0],
                    sleep=lambda delay:now.__setitem__(0,now[0]+delay))
    with pytest.raises(ModelError): model([],100,32)
    assert timeouts==[100,68] and now[0]==34 and len(model.attempts)==2


def test_total_budget_reserves_unknown_attempts_and_blocks_before_send(monkeypatch,tmp_path):
    monkeypatch.setenv(CONFIG['api_key_env'], 'SECRET')
    budget=CostBudget(.6,.1,.4)
    def respond(*a,**kw): raise IncompleteRead(b'')
    model=ChatModel(CONFIG,allow_api=True,transport=respond,sleep=lambda _:None,budget=budget)
    _,summary=run(model,lambda d:None,CONFIG,output=tmp_path)
    assert budget.spent==.5 and len(model.attempts)==1
    assert summary['stop_reason']=='pilot_budget' and not summary['valid_for_analysis']
    budget.settle(.05)
    assert budget.spent==pytest.approx(.15)


@pytest.mark.parametrize('outcome,expected,count', [('success','complete',2),
    ('failure','restarts_exhausted',2),('budget','requires_user',1),('http','requires_user',1)])
@pytest.mark.parametrize('enforce_budget', [True,False])
def test_supervisor_restarts_whole_batch_with_lifetime_limit_and_budget(tmp_path,monkeypatch,outcome,expected,count,enforce_budget):
    settings=dict(pilot_id='c2_pilot_v2',runs=3) if enforce_budget else dict(
        pilot_id='gpt6_luna_pilot',runs=3,budget_usd=1.)
    calls=[]
    def batch(*a,**kw):
        calls.append(kw['output'])
        good=outcome=='success' and len(calls)==2
        reason='pilot_budget' if outcome=='budget' else 'infrastructure'
        detail='HTTP 401' if outcome=='http' else 'connection failed'
        return [(kw['output'],dict(valid_for_analysis=good,stop_reason=reason,stop_detail=detail))]*(3 if good else 1)
    monkeypatch.setattr(pilot,'run_batch',batch)
    budget=CostBudget(5,.7,.4) if enforce_budget else None
    pilot.run_supervised(settings,'{}',None,None,CONFIG,budget=budget,restarts_used=1,output=tmp_path)
    state=json.loads((tmp_path/'supervision.json').read_text())
    assert state['status']==expected and len(calls)==count and state['restarts_used']==1+count
    assert state['cost_bound_usd']==(.7 if enforce_budget else None)
    assert state['total_budget_usd']==(5 if enforce_budget else 1)
    assert state['total_budget_enforced']==enforce_budget and state['pilot_id']==settings['pilot_id']
    assert state['batches'][-1]['selected_for_report']==(expected=='complete')
    assert (tmp_path/'LOG.md').exists()
    with pytest.raises(ValueError,match='overwritten'):
        pilot.run_supervised(settings,'{}',None,None,CONFIG,budget=budget,restarts_used=1,output=tmp_path)


def test_supervisor_records_ssh_failure_before_run_directory_exists(tmp_path,monkeypatch):
    def batch(*a,**kw): raise subprocess.TimeoutExpired('ssh',30)
    monkeypatch.setattr(pilot,'run_batch',batch)
    results=pilot.run_supervised(dict(pilot_id='c2_pilot_v2',runs=3),'{}',None,None,CONFIG,
        budget=CostBudget(5,.7,.4),restarts_used=2,output=tmp_path)
    assert results[0][1]['failure_source']=='infrastructure'
    assert json.loads((tmp_path/'supervision.json').read_text())['status']=='restarts_exhausted'
