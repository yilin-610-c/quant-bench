"""Capture wire evidence without changing model semantics or retry policy."""
import io
import json
from pathlib import Path
import sys
from http.client import IncompleteRead
import pytest
from qkbench.agent.model import ChatModel, FakeModel
from qkbench.agent import pilot, __main__ as cli
from qkbench.agent.runner import run
from qkbench.harness.environment import ROOT
from tests.test_agent import CONFIG, CODE, ScriptedEvaluator
from tests.test_model_stream import chunk, stream, BrokenStream, USAGE


@pytest.mark.parametrize('ending', ['done','eof','transport_error'])
def test_complete_response_records_actual_ending_and_preserves_reply(tmp_path,monkeypatch,ending):
    monkeypatch.setenv(CONFIG['api_key_env'],'SECRET')
    chunks=[chunk(reasoning='think'),chunk(content='an'),chunk(content='swer'),chunk(finish='stop',usage=USAGE)]
    chunks=[dict(c,id='completion-id') for c in chunks]
    response=(BrokenStream(IncompleteRead(b''),chunks) if ending=='transport_error' else
              stream(chunks,done=ending=='done'))
    wire=response.getvalue()
    response.headers={'x-request-id':'request-id','content-type':'text/event-stream',
                      'set-cookie':'SECRET','authorization':'Bearer SECRET'}
    response.status=200
    model=ChatModel(CONFIG,allow_api=True,transport=lambda *a,**kw:response)
    model.diagnostic_prefix=tmp_path/'round-01'
    reply=model([dict(role='user',content='unchanged')],500,32)
    trace=model.attempts[0]['stream_diagnostics']
    assert reply.content=='answer' and model.reasoning_content=='think' and reply.usage==USAGE
    assert trace['stream_end']==ending and trace['done_received']==(ending=='done')
    assert trace['accepted_after_transport_error']==(ending=='transport_error')
    assert trace['finish_received'] and trace['usage_received'] and trace['http_status']==200
    assert trace['response_ids']==['completion-id']
    assert trace['response_headers']=={'x-request-id':'request-id','content-type':'text/event-stream'}
    assert trace['content_delta_count']==2 and trace['reasoning_content_delta_count']==1
    assert trace['json_chunks']==4 and trace['sse_data_events']==4+(ending=='done')
    # The existing parser returns at [DONE]; it does not consume the trailing blank line.
    consumed=wire[:-1] if ending=='done' else wire
    assert trace['received_bytes']==len(consumed) and Path(trace['raw_sse_path']).read_bytes()==consumed
    body=json.loads(Path(trace['request_body_path']).read_text())
    assert body['messages']==[dict(role='user',content='unchanged')] and body['max_tokens']==32
    assert 'SECRET' not in ''.join(p.read_text() for p in tmp_path.iterdir())


def test_broken_attempt_keeps_partial_wire_separate_from_retry(tmp_path,monkeypatch):
    monkeypatch.setenv(CONFIG['api_key_env'],'SECRET')
    responses=iter([BrokenStream(IncompleteRead(b'partial SECRET'),[chunk(reasoning='unfinished')]),
                    stream([chunk(content=CODE),chunk(finish='stop',usage=USAGE)])])
    model=ChatModel(CONFIG,allow_api=True,transport=lambda *a,**kw:next(responses),sleep=lambda _:None)
    evaluator=ScriptedEvaluator(None,[(True,.1,None)])
    directory,summary=run(model,lambda d:evaluator,CONFIG,output=tmp_path,rounds=1)
    attempts=[json.loads(l) for l in (directory/'requests.jsonl').read_text().splitlines()]
    assert summary['passed'] and summary['rounds']==1 and len(attempts)==2
    first,last=[a['stream_diagnostics'] for a in attempts]
    assert first['stream_end']=='transport_error' and first['transport_error']=='IncompleteRead'
    assert first['exception_partial_bytes']==len(b'partial SECRET') and not first['finish_received']
    assert Path(first['raw_sse_path']).read_bytes().endswith(b'partial [REDACTED_API_KEY]')
    assert last['stream_end']=='done' and first['raw_sse_path']!=last['raw_sse_path']
    assert Path(first['request_body_path']).read_bytes()==Path(last['request_body_path']).read_bytes()
    assert first['credential_redactions']==1
    assert 'SECRET' not in ''.join(p.read_text() for p in directory.rglob('*') if p.is_file())


def test_empty_stop_keeps_terminal_evidence_without_new_retry(tmp_path,monkeypatch):
    monkeypatch.setenv(CONFIG['api_key_env'],'SECRET')
    usage=dict(prompt_tokens=10,completion_tokens=12,completion_tokens_details=dict(reasoning_tokens=12))
    wire=stream([chunk(reasoning='unfinished reasoning'),chunk(finish='stop',usage=usage)]).getvalue()
    model=ChatModel(CONFIG,allow_api=True,transport=lambda *a,**kw:io.BytesIO(wire))
    directory,summary=run(model,lambda d:None,CONFIG,output=tmp_path,rounds=8)
    row=json.loads((directory/'trajectory.jsonl').read_text())
    trace=row['request_attempts'][0]['stream_diagnostics']
    assert summary['stop_reason']=='infrastructure' and len(model.attempts)==1
    assert trace['stream_end']=='done' and trace['content_delta_count']==0
    assert trace['reasoning_content_delta_count']==1 and row['answer_tokens']==0
    assert Path(trace['raw_sse_path']).read_bytes()==wire[:-1]


@pytest.mark.parametrize('partial', [b'data: {"choices":',b'data: "\xe4'])
def test_silent_eof_mid_event_is_visible(tmp_path,monkeypatch,partial):
    monkeypatch.setenv(CONFIG['api_key_env'],'SECRET')
    responses=iter([io.BytesIO(partial),stream([chunk(content='answer'),chunk(finish='stop',usage=USAGE)])])
    model=ChatModel(CONFIG,allow_api=True,transport=lambda *a,**kw:next(responses),sleep=lambda _:None)
    model.diagnostic_prefix=tmp_path/'round-01'
    assert model([],500,32).content=='answer'
    trace=model.attempts[0]['stream_diagnostics']
    assert trace['stream_end']=='eof' and not trace['done_received']
    assert Path(trace['raw_sse_path']).read_bytes()==partial


def test_single_pilot_run_keeps_settings_and_starts_fresh(tmp_path):
    settings,text=pilot.load_pilot(ROOT/'configs/pilots/c2_pilot_v2.json')
    calls=[]
    def factory():
        calls.append(1)
        return FakeModel([CODE]*8)
    evaluator=ScriptedEvaluator(None,[(True,.1,None)]*8)
    results=pilot.run_batch(settings,text,factory,lambda d:evaluator,CONFIG,output=tmp_path,pilot_run=3)
    directory,summary=results[0]
    row=json.loads((directory/'trajectory.jsonl').read_text().splitlines()[0])
    assert len(results)==len(calls)==1 and summary['pilot_run']==3 and summary['rounds']==8
    assert summary['pilot_config_text']==text and summary['pilot_config']['runs']==3
    assert summary['seconds']==5400 and summary['cost_budget']==1 and summary['eval_timeout']==600
    assert [m['role'] for m in row['prompt_summary']]==['system','user']
    assert [c[2] for c in evaluator.calls]==['dev']*8+['hidden']


def test_single_run_cli_preserves_global_cost_guard_after_chdir(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys,'argv',['agent','--pilot-config',str(ROOT/'configs/pilots/c2_pilot_v2.json'),
        '--pilot-run','3','--allow-api','--prior-cost-bound','1.9490544','--output','new-run'])
    def batch(p,text,model_factory,evaluator_factory,config,**kw):
        assert kw['pilot_run']==3 and p['runs']==3 and p['rounds']==8
        model=model_factory()
        elsewhere=tmp_path/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
        model.budget.reserve()
        saved=json.loads((tmp_path/'new-run/budget.json').read_text())
        assert saved['cost_bound_usd']==pytest.approx(1.9490544+.393216)
        assert saved['total_budget_usd']==5 and saved['pilot_run']==3
        return [(tmp_path,dict(valid_for_analysis=True))]
    monkeypatch.setattr(cli,'run_batch',batch)
    assert cli.main()==0


@pytest.mark.parametrize('extra', [[],['--prior-cost-bound','1.9490544','--supervise','--restarts-used','0']])
def test_single_run_cannot_drop_budget_or_enable_batch_restarts(tmp_path,monkeypatch,extra):
    monkeypatch.setattr(sys,'argv',['agent','--pilot-config',str(ROOT/'configs/pilots/c2_pilot_v2.json'),
                                  '--pilot-run','3','--allow-api','--output',str(tmp_path)]+extra)
    with pytest.raises(SystemExit) as exc: cli.main()
    assert exc.value.code==2
