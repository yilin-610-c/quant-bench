"""Offline reference-agent acceptance and disclosure-boundary regressions."""
from copy import deepcopy
from functools import partial
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
from qkbench.agent import evaluator as transport
from qkbench.agent.evaluator import Evaluator, envelope
from qkbench.agent.model import ChatModel, FakeModel, ModelReply, load_config
from qkbench.agent.runner import extract_code, initial_messages, run
from qkbench.harness.environment import ROOT
from qkbench.harness.feedback import failure_feedback

CONFIG = load_config(ROOT/'configs/agents/example.json') | dict(input_price_per_million=1, output_price_per_million=2)
CODE = '```python\n# candidate\ndef prepare(w, s): pass\ndef run(c, i, o): pass\ndef release(c): pass\n```'


class ScriptedEvaluator:
    def __init__(self, directory, verdicts):
        self.verdicts, self.calls = iter(verdicts), []

    def __call__(self, code, task, split, level, timeout):
        self.calls.append((code, task, split, level, timeout))
        passed, score, category = next(self.verdicts) if split == 'dev' else (True, .25, None)
        return dict(passed=passed, score=score, failures=[category] if category else [],
                    feedback=failure_feedback(category, level) if category else 'HARNESS PASS',
                    sol_ratios=[score], custom_kernel=True, result_path='PRIVATE_RESULT_PATH',
                    seed='PRIVATE_SEED', cache='PRIVATE_CACHE_ANSWER')


def test_convergence_best_hidden_once_and_context_boundary(tmp_path):
    (tmp_path/'.cache').mkdir()
    (tmp_path/'.cache/answer').write_text('PRIVATE_CACHE_ANSWER')
    evaluator = ScriptedEvaluator(None, [(False,None,'build_error'),(True,.4,None),(True,.2,None)])
    seen = []
    def model(messages, timeout, max_tokens):
        assert Path.cwd() != ROOT and not (Path.cwd()/'results').exists()
        assert not (Path.cwd()/'.cache').exists() and not tmp_path.is_relative_to(Path.cwd())
        seen.append(deepcopy(messages))
        return ModelReply(CODE.replace('# candidate',f'# round {len(seen)}'), dict(prompt_tokens=10,completion_tokens=20))
    directory, summary = run(model, lambda d:evaluator, CONFIG, output=tmp_path, rounds=3)
    assert summary['passed'] and summary['best_round'] == 2 and summary['final_sol_ratio'] == .25
    assert summary['total_tokens'] == 90 and summary['estimated_cost'] == pytest.approx(.00015)
    assert [c[2] for c in evaluator.calls] == ['dev','dev','dev','hidden']
    assert '# round 2' in evaluator.calls[-1][0] and '# round 2' in (directory/'best.py').read_text()
    assert 'build_error' in seen[1][-1]['content']
    assert seen[2][-1] == dict(role='user',content='HARNESS PASS')
    assert all(s not in json.dumps(seen) for s in ('PRIVATE_',str(tmp_path)))
    assert len([m for m in seen[-1] if m['role']=='system']) == 1
    assert len((directory/'trajectory.jsonl').read_text().splitlines()) == 3
    assert json.loads((directory/'summary.json').read_text()) == summary


@pytest.mark.parametrize('reply', ['no code', '```python\n```', '```python\ndef run(): pass\n```'])
def test_extraction_failure_round_limit(tmp_path, reply):
    evaluator = ScriptedEvaluator(None, [])
    directory, summary = run(FakeModel([reply,reply]), lambda d:evaluator, CONFIG, output=tmp_path, rounds=2)
    assert not evaluator.calls and not summary['passed']
    assert summary['stop_reason'] == 'round_limit' and summary['failure_categories'] == ['code_extraction']*2
    assert 'code_extraction' in (directory/'trajectory.jsonl').read_text()
    with pytest.raises(ValueError): extract_code(reply)


@pytest.mark.parametrize('limit', [dict(token_budget=20), dict(cost_budget=.00001)])
def test_budget_stops_and_reserves_one_hidden(tmp_path, limit):
    evaluator = ScriptedEvaluator(None, [(True,.1,None)])
    _, summary = run(FakeModel([CODE]*8), lambda d:evaluator, CONFIG, output=tmp_path, **limit)
    assert summary['rounds'] == 1 and summary['stop_reason'] == 'budget'
    assert [c[2] for c in evaluator.calls] == ['dev','hidden']


def test_timeout_and_missing_usage_are_not_zero(tmp_path):
    def timeout(*a): raise TimeoutError
    _, summary = run(timeout, lambda d:None, CONFIG, output=tmp_path)
    assert summary['stop_reason'] == 'infrastructure' and summary['estimated_cost'] is None
    evaluator = ScriptedEvaluator(None, [(False,None,'build_error')]*2)
    _, summary = run(lambda *a:ModelReply(CODE,None), lambda d:evaluator, CONFIG, output=tmp_path, cost_budget=1,rounds=2)
    assert summary['stop_reason'] == 'round_limit' and summary['rounds']==2 and summary['total_tokens'] is None
    _, summary = run(lambda *a:ModelReply(None,dict(prompt_tokens=10,completion_tokens=20)),lambda d:None,CONFIG,output=tmp_path,rounds=1)
    assert summary['failure_categories'] == ['model_error'] and not summary['valid_for_analysis'] and summary['total_tokens'] == 30
    assert summary['estimated_cost'] == pytest.approx(.00005)


def test_search_deadline_stops_before_evaluation(tmp_path):
    now = [0.]
    def slow_model(*args):
        now[0] += 2
        return ModelReply(CODE, dict(prompt_tokens=1,completion_tokens=1))
    evaluator = ScriptedEvaluator(None, [])
    _, summary = run(slow_model,lambda d:evaluator,CONFIG,output=tmp_path,seconds=1,clock=lambda:now[0])
    assert summary['stop_reason'] == 'timeout' and not evaluator.calls


def test_information_feedback_and_score_levels():
    for task in ('c1','c2'):
        messages = initial_messages(task, 'I0')
        system, spec = messages[0]['content'], messages[1]['content']
        assert len(messages) == 2 and 'def prepare(' in spec and 'Triton 3.4.0' in spec
        # Self-contained English specification; the human-facing contract is not sent.
        assert not any('\u4e00' <= ch <= '\u9fff' for ch in system + spec)
        assert 'Semantic Contract' not in spec and 'load_inline' in spec
    for level in ('I1','I2'):
        with pytest.raises(ValueError,match='reserved'): initial_messages('c2',level)
    result = dict(task='c2',split='dev',summary=dict(passed=True,failure_counts={}),cases=[],
                  workloads=[dict(name='test',shape=[1,1],passed=True,score_eligible=True,sol_ratio=r) for r in (.1,.4)],
                  result_path='PRIVATE',environment={})
    assert envelope(result,'standard')['score'] == pytest.approx(.2)
    assert 'PRIVATE' not in envelope(result,'standard')['feedback']
    assert json.loads(envelope(result,'minimal')['feedback']) == dict(passed=True,failure_categories=[])
    result['workloads'][0]['score_eligible'] = False
    assert envelope(result,'standard')['score'] is None


def test_mock_chat_transport_and_key_redaction(monkeypatch, tmp_path):
    monkeypatch.setenv('QKBENCH_API_KEY','TEST-SECRET-MARKER')
    def respond(request, timeout):
        assert request.full_url.endswith('/v1/chat/completions')
        assert request.headers['Authorization'] == 'Bearer TEST-SECRET-MARKER'
        assert json.loads(request.data)['max_tokens'] == 32 and timeout == 5
        return io.StringIO(json.dumps(dict(choices=[dict(message=dict(content=CODE),finish_reason='length')],usage=dict(prompt_tokens=1,completion_tokens=2))))
    with pytest.raises(ValueError): ChatModel(CONFIG)
    reply, usage, finish, served, fingerprint = ChatModel(CONFIG,allow_api=True,transport=respond)([dict(role='user',content='spec')],5,32)
    assert reply == CODE and usage['completion_tokens'] == 2 and finish == 'length'
    def fail(*a,**kw): raise RuntimeError('TEST-SECRET-MARKER')
    model = ChatModel(CONFIG,allow_api=True,transport=fail)
    directory, summary = run(model,lambda d:None,CONFIG,output=tmp_path)
    assert summary['stop_reason'] == 'infrastructure' and summary['estimated_cost'] is None
    assert 'TEST-SECRET-MARKER' not in ''.join(p.read_text() for p in directory.iterdir())
    assert 'RuntimeError' in json.loads((directory/'trajectory.jsonl').read_text())['controller_error']


@pytest.mark.parametrize('thinking', ['disabled','enabled'])
def test_optional_thinking_is_explicit_and_validated(tmp_path, monkeypatch, thinking):
    path=tmp_path/'config.json'
    path.write_text(json.dumps(CONFIG | dict(thinking=thinking)))
    config=load_config(path)
    monkeypatch.setenv('QKBENCH_API_KEY','TEST-SECRET-MARKER')
    def respond(request,**kw):
        assert json.loads(request.data)['thinking']==dict(type=thinking)
        return io.StringIO(json.dumps(dict(choices=[dict(message=dict(content=CODE))],usage={})))
    assert ChatModel(config,allow_api=True,transport=respond)([],5,32)[0]==CODE
    path.write_text(json.dumps(CONFIG | dict(thinking='unknown')))
    with pytest.raises(ValueError,match='thinking'): load_config(path)


@pytest.mark.parametrize('backend', ['local','h100'])
def test_evaluator_transport_cleans_credentials(monkeypatch, tmp_path, backend):
    monkeypatch.setenv('QKBENCH_API_KEY','TEST-SECRET-MARKER')
    def execute(command, **kw):
        assert 'QKBENCH_API_KEY' not in kw['env']
        assert 'TEST-SECRET-MARKER' not in json.dumps([command,kw])
        assert kw['cwd'] == '/tmp'
        payload=json.loads(kw['input'])
        assert payload['measure'] == (backend == 'h100')
        if backend == 'h100':
            assert command[:4] == ['ssh','-o','BatchMode=yes','h100']
            assert 'CUDA_VISIBLE_DEVICES=2' in command[4] and '--kill-after=5' in command[4]
        return SimpleNamespace(returncode=0,stdout='{"feedback":"safe"}')
    monkeypatch.setattr(transport.subprocess,'run',execute)
    assert Evaluator(tmp_path,backend=backend,gpu=2)('code','c2','dev','minimal',10)['feedback'] == 'safe'
    monkeypatch.setattr(transport.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=124))
    with pytest.raises(RuntimeError,match='deadline'): Evaluator(tmp_path,backend=backend)('code','c2','dev','standard',1)


def test_fake_model_real_harness_repairs_compile_error(tmp_path, monkeypatch):
    monkeypatch.setenv('QKBENCH_API_KEY','TEST-SECRET-MARKER')
    # A scripted test response, never part of the real model's initial prompt.
    source = (ROOT/'tests/fixtures/standalone_cpu_solution.py').read_text()
    source = 'import os\nfrom pathlib import Path\nassert "QKBENCH_API_KEY" not in os.environ\nassert not Path("results").exists()\nassert not Path(".cache").exists()\n'+source
    directory, summary = run(FakeModel([CODE.replace('# candidate','invalid python @@@'),'```python\n'+source+'\n```']),
                             partial(Evaluator,backend='local'), CONFIG,output=tmp_path,rounds=2)
    assert summary['passed'] and summary['best_round'] == 2
    assert summary['model_adapter'] == 'FakeModel'
    assert summary['final_sol_ratio'] is None and summary['final']['custom_kernel'] is None
    rows = [json.loads(s) for s in (directory/'trajectory.jsonl').read_text().splitlines()]
    assert rows[0]['failure_category'] == 'build_error' and rows[1]['failure_category'] is None
    assert len(list((directory/'evaluations').glob('*/result.json'))) == 3


def test_last_complete_interface_and_multiple_blocks_are_diagnostic(tmp_path):
    last = CODE.replace('# candidate', '# final')
    reply = CODE+'\n'+last+'\n```python\ndef run(): pass\n```'
    evaluator = ScriptedEvaluator(None, [(True,.1,None)])
    directory, summary = run(FakeModel([reply]),lambda d:evaluator,CONFIG,output=tmp_path,rounds=1)
    assert summary['passed'] and summary['failure_categories'] == [None]
    assert evaluator.calls[0][0] == extract_code(last)
    row = json.loads((directory/'trajectory.jsonl').read_text())
    assert 'reply contains 3 code blocks' in row['format_note'] and row['failure_category'] is None
    assert row['format_note'].isascii()


@pytest.mark.parametrize('level', ['minimal','standard'])
@pytest.mark.parametrize('reply,reason', [('no code','No complete Python code block'),
    ('```python\ndef run(): pass\n```','missing required interface functions')])
def test_truncation_and_extraction_reasons_reach_next_round(tmp_path, level, reply, reason):
    seen=[]
    def model(messages,*args):
        seen.append(deepcopy(messages))
        return ModelReply(reply,dict(prompt_tokens=10,completion_tokens=16384),'length')
    evaluator = ScriptedEvaluator(None, [])
    directory, summary = run(model,lambda d:evaluator,CONFIG,output=tmp_path,rounds=2,feedback_level=level)
    detail = seen[1][-1]['content']
    assert 'Your reply was truncated at 16384 tokens. Please output only the complete code.' in detail and reason in detail
    assert detail.isascii()
    assert summary['failure_categories'] == ['code_extraction']*2 and not evaluator.calls
    assert all(json.loads(line)['finish_reason']=='length' for line in (directory/'trajectory.jsonl').read_text().splitlines())


@pytest.mark.parametrize('usage,position', [(dict(prompt_tokens=1,completion_tokens=42),'42 tokens'),
                                          (None,'an unknown token count')])
def test_length_with_complete_code_still_evaluates_and_warns(tmp_path, usage, position):
    evaluator = ScriptedEvaluator(None, [(True,.1,None)])
    directory, summary = run(lambda *a:ModelReply(CODE,usage,'length'),
                            lambda d:evaluator,CONFIG,output=tmp_path,rounds=1)
    assert summary['passed']
    detail = json.loads((directory/'trajectory.jsonl').read_text())['feedback']
    assert f'Your reply was truncated at {position}. Please output only the complete code.' in detail
    assert detail.isascii()


@pytest.mark.parametrize('extra', [{}, {'usage':None}, {'usage':{}}, {'usage':{'prompt_tokens':None}}])
def test_mock_chat_missing_usage_continues_without_cost_cap(tmp_path, monkeypatch, extra):
    monkeypatch.setenv('QKBENCH_API_KEY','TEST-SECRET-MARKER')
    def respond(*args,**kwargs):
        return io.StringIO(json.dumps(dict(choices=[dict(message=dict(content=CODE),finish_reason='stop')]) | extra))
    evaluator = ScriptedEvaluator(None, [(True,.1,None)]*2)
    directory, summary = run(ChatModel(CONFIG,allow_api=True,transport=respond),lambda d:evaluator,
                            CONFIG,output=tmp_path,rounds=2)
    assert summary['rounds']==2 and summary['passed'] and not summary['usage_complete']
    assert summary['estimated_cost'] is None and summary['total_tokens'] is None
    assert 'TypeError' not in (directory/'trajectory.jsonl').read_text()


def test_no_cumulative_token_limit(tmp_path):
    evaluator = ScriptedEvaluator(None, [(False,None,'build_error')]*8)
    limits=[]
    def model(messages,timeout,max_tokens):
        limits.append(max_tokens)
        return ModelReply(CODE,dict(prompt_tokens=64000,completion_tokens=100))
    _, summary = run(model,lambda d:evaluator,CONFIG,output=tmp_path)
    assert summary['rounds']==8 and summary['stop_reason']=='round_limit'
    assert summary['total_tokens']==8*64100 and limits==[CONFIG['max_tokens']]*8
    assert summary['token_budget'] is None
    assert load_config(ROOT/'configs/agents/deepseek_flash_thinking.json')['thinking']=='enabled'


@pytest.mark.parametrize('payload', [{'choices':None}, {'choices':[]}, {'choices':[{'message':None}]}])
def test_invalid_provider_response_has_explicit_sanitized_error(monkeypatch, payload):
    from qkbench.agent.model import ModelError
    monkeypatch.setenv('QKBENCH_API_KEY','TEST-SECRET-MARKER')
    model=ChatModel(CONFIG,allow_api=True,transport=lambda *a,**kw:io.StringIO(json.dumps(payload)))
    with pytest.raises(ModelError,match='no valid'):
        model([],5,32)
