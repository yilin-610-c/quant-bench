"""One conversation, one candidate per round; no model filesystem tools."""
from datetime import datetime, timezone
import json
import hashlib
import math
import os
from pathlib import Path
import re
import tempfile
import time
from uuid import uuid4
from .model import ModelError, PilotBudgetExceeded, usage_cost
from .pilot import revisions
from qkbench.harness.audit import audit_flags
from qkbench.harness.failures import exception_source, failure_source, combined_source
from qkbench.harness.feedback import failure_feedback
from qkbench.tasks.c1c2.task import C1C2Task


def extract_code(reply, diagnostics=None):
    blocks = re.findall(r'^[ \t]*```([^\n`]*)\n(.*?)^[ \t]*```[ \t\r]*$', reply, re.MULTILINE|re.DOTALL)
    if diagnostics is not None and len(blocks) > 1:
        diagnostics['format_note'] = f'The reply contains {len(blocks)} code blocks; selecting the last Python block with the complete interface.'
    python = [code for language, code in blocks if language.strip().lower() in ('python','py','')]
    if not python:
        raise ValueError('No complete Python code block found (both opening and closing fences are required).')
    reasons = []
    for index, code in reversed(list(enumerate(python, 1))):
        missing = [name for name in ('prepare','run','release')
                   if not re.search(r'^def[ \t]+'+name+r'[ \t]*\(', code, re.MULTILINE)]
        if not missing:
            return code.strip()+'\n'
        reasons.append(f'Python code block {index} is missing required interface functions: '+', '.join('def '+name for name in missing))
    raise ValueError('; '.join(reasons)+'.')


def initial_messages(task_id, info_level):
    if info_level != 'I0':
        raise ValueError('I1/I2 reserved; paper excerpts are not yet implemented')
    task = C1C2Task(task_id)
    prompts = Path(__file__).with_name('prompts')
    # The English task specification is self-contained and agent-facing; the
    # contract under contracts/ remains the human-facing authority it is derived from.
    return [dict(role='system', content=(prompts/'system.txt').read_text()),
            dict(role='user', content=task.task_path.read_text())]


def token_breakdown(usage):
    """Keep unknown counts null; reasoning is already included in completion."""
    if not isinstance(usage, dict):
        return None, None
    details = usage.get('completion_tokens_details')
    reasoning = details.get('reasoning_tokens') if isinstance(details, dict) else None
    if reasoning is None:
        reasoning = usage.get('reasoning_tokens')
    if type(reasoning) is not int or reasoning < 0:
        return None, None
    completion = usage.get('completion_tokens')
    answer = completion-reasoning if type(completion) is int and completion >= reasoning else None
    return reasoning, answer


def run(model, evaluator_factory, config, task='c2', *, output='results/agent_runs',
        rounds=8, seconds=1800, token_budget=None, cost_budget=None,
        feedback_level='standard', info_level='I0', eval_timeout=600, clock=time.monotonic,
        backend='local', gpu=None, gpus=None, max_gpu_wait_seconds=7200, call_timeout=120, allow_api=False, allow_dirty=False,
        pilot_config=None, pilot_config_text=None, pilot_run=None):
    if (rounds < 1 or not math.isfinite(seconds) or seconds <= 0
            or not math.isfinite(eval_timeout) or eval_timeout <= 0 or feedback_level not in ('minimal','standard')):
        raise ValueError('Invalid round/time/feedback settings')
    if cost_budget is not None and (not math.isfinite(cost_budget) or cost_budget <= 0):
        raise ValueError('cost_budget must be finite and positive')
    if token_budget is not None and (type(token_budget) is not int or token_budget < 1):
        raise ValueError('token_budget must be a positive integer or None')
    code_state, formal = revisions(backend, allow_api and pilot_config is not None, allow_dirty)
    messages = initial_messages(task, info_level)
    prompt_hashes = {name:hashlib.sha256(message['content'].encode()).hexdigest()
                     for name,message in zip(('system_sha256','task_sha256'),messages,strict=True)}
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid4().hex[:8]
    directory = Path(output).resolve()/run_id
    directory.mkdir(parents=True)
    (directory/'trajectory.jsonl').touch()
    evaluator = evaluator_factory(directory)
    def gpu_wait():
        return getattr(evaluator, 'gpu_wait_seconds', 0.)
    def active_elapsed():
        return clock()-started-gpu_wait()
    commit, dirty = code_state['local']['commit'], code_state['local']['dirty']
    valid, served_models, sources = True, set(), []
    started = clock()
    prompt_tokens = completion_tokens = 0
    reasoning_tokens = answer_tokens = 0
    reasoning_known = answer_known = True
    cost, known = 0., True
    attempts = []
    best = None
    contended_count = 0
    failures, count, reason, stop_detail = [], 0, 'round_limit', None
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='qkbench-agent-') as work:
        # Model work is never rooted in a repository or results hierarchy.
        os.chdir(work)
        try:
            for number in range(1, rounds+1):
                remaining = seconds-active_elapsed()
                if remaining <= 0: reason='timeout'; break
                if ((token_budget is not None and prompt_tokens+completion_tokens >= token_budget)
                        or (cost_budget is not None and cost >= cost_budget)):
                    reason='budget'; break
                row = dict(round=number, prompt_summary=[dict(role=m['role'], characters=len(m['content'])) for m in messages],
                           reply=None, code=None, feedback=None, usage=None, finish_reason=None,
                           model=None, system_fingerprint=None, audit_flags=[], failure_source=None,
                           reasoning_tokens=None, answer_tokens=None, gpu=None, gpu_state=None,
                           gpu_wait_seconds=0., measurement_contended=False, request_attempts=[],
                           reasoning_content=None, response_received=False)
                if hasattr(model, 'attempt_logger'):
                    def record_attempt(attempt):
                        with (directory/'requests.jsonl').open('a') as log:
                            log.write(json.dumps(dict(round=number, **attempt), ensure_ascii=False)+'\n')
                    model.attempt_logger = record_attempt
                if hasattr(model, 'diagnostic_prefix'):
                    model.diagnostic_prefix = directory/'streams'/f'round-{number:02d}'
                protocol_notes = []
                tick = clock()
                wait_before = gpu_wait()
                category, verdict, stage = None, None, 'model'
                try:
                    # Support both max_tokens (DeepSeek) and max_completion_tokens (OpenAI)
                    max_output = config.get('max_completion_tokens', config.get('max_tokens'))
                    limit = max_output if token_budget is None else min(
                        max_output, token_budget-prompt_tokens-completion_tokens)
                    response = model(messages, remaining, limit)
                    row['response_received'] = True
                    row['reasoning_content'] = getattr(model, 'reasoning_content', None)
                    reply, usage, finish_reason = response.content, response.usage, response.finish_reason
                    row.update(reply=reply, usage=usage, finish_reason=finish_reason,
                               model=response.model, system_fingerprint=response.system_fingerprint)
                    if isinstance(response.model, str): served_models.add(response.model)
                    if finish_reason == 'length':
                        n = usage.get('completion_tokens') if isinstance(usage, dict) else None
                        position = f'{n} tokens' if type(n) is int and n >= 0 else 'an unknown token count'
                        protocol_notes.append(f'Your reply was truncated at {position}. Please output only the complete code.')
                    if reply is not None and not isinstance(reply, str):
                        raise ModelError('Model response contains an invalid text reply')
                    if not (reply or '').strip() and finish_reason != 'length':
                        raise ModelError('Model response contains no text reply')
                    stage = 'protocol'
                    messages.append(dict(role='assistant',content=reply or ''))
                    try:
                        row['code'] = extract_code(reply or '', row)
                    except ValueError as exc:
                        category='truncated_no_code' if finish_reason == 'length' else 'code_extraction'
                        row['extraction_error'] = str(exc)
                        if category == 'truncated_no_code':
                            protocol_notes = ['Your response reached the output token limit before producing code']
                        else:
                            protocol_notes.append(str(exc))
                    if row['code'] is not None:
                        row['audit_flags'] = audit_flags(row['code'])
                        (directory/f'round-{number}.py').write_text(row['code'])
                        left = seconds-active_elapsed()
                        if left <= 0: raise TimeoutError
                        stage = 'evaluation'
                        verdict = evaluator(row['code'],task,'dev',feedback_level,min(left,eval_timeout))
                        row['evaluation'] = verdict
                        row['requires_manual_review'] = bool(verdict['passed'] and row['audit_flags'])
                        row['failure_source'] = verdict.get('failure_source') or combined_source(
                            [dict(failure_category=f) for f in verdict['failures']])
                        row['feedback'] = verdict['feedback']
                        category = ','.join(verdict['failures']) or None
                        score = verdict['score']
                        if verdict['passed'] and (best is None or (score is not None and (best['score'] is None or score > best['score']))):
                            best = dict(round=number,code=row['code'],score=score)
                            (directory/'best.py').write_text(row['code'])
                except Exception as exc:
                    category = 'model_error' if stage == 'model' else getattr(exc,'category','evaluation_error')
                    if isinstance(exc, PilotBudgetExceeded):
                        category=None; reason='pilot_budget'; stop_detail=str(exc)
                    elif stage == 'protocol' and isinstance(exc, TimeoutError):
                        category='timeout'; reason='timeout'
                    else:
                        row['failure_source'] = ('infrastructure' if stage == 'model' else
                            'unknown' if isinstance(exc, TimeoutError) else exception_source(exc))
                    row['controller_error'] = str(exc) if stage != 'model' or isinstance(exc,ModelError) else type(exc).__name__
                row['request_attempts'] = list(getattr(model, 'attempts', []))
                attempts.extend(row['request_attempts'])
                usages = [a['usage'] for a in row['request_attempts']] if row['request_attempts'] else (
                    [] if reason == 'pilot_budget' else [row['usage']])
                for usage in usages:
                    attempt_cost = usage_cost(usage, config)
                    if attempt_cost is None:
                        known=False
                    else:
                        cost+=attempt_cost
                        prompt_tokens+=usage['prompt_tokens']
                        completion_tokens+=usage['completion_tokens']
                    thinking, answer = token_breakdown(usage)
                    if thinking is None: reasoning_known=False
                    else: reasoning_tokens+=thinking
                    if answer is None: answer_known=False
                    else: answer_tokens+=answer
                if stage == 'evaluation':
                    metadata = verdict if verdict is not None else getattr(evaluator, 'last_metadata', {})
                    row.update({k:metadata[k] for k in ('gpu','gpu_state','measurement_contended') if k in metadata})
                row['gpu_wait_seconds'] = gpu_wait()-wait_before
                contended_count += row['measurement_contended'] is True
                thinking, answer = token_breakdown(row['usage'])
                row.update(reasoning_tokens=thinking, answer_tokens=answer)
                row['failure_source'] = row['failure_source'] or (failure_source(category) if reason != 'timeout' else None)
                invalid = row['failure_source'] in ('infrastructure','unknown') or reason == 'pilot_budget'
                if invalid:
                    valid=False
                    if reason != 'pilot_budget':
                        reason='infrastructure' if row['failure_source']=='infrastructure' else 'unknown_eval_failure'
                        stop_detail=row.get('controller_error') or (verdict or {}).get('error') or row['feedback'] or category
                    row['feedback']=None
                elif row['feedback'] is None:
                    row['feedback'] = failure_feedback(category, feedback_level)
                if protocol_notes and not invalid:
                    detail = '\n'.join(protocol_notes)
                    row['feedback'] = (json.dumps(json.loads(row['feedback']) | {'protocol_detail':detail}, ensure_ascii=False)
                                       if feedback_level == 'minimal' else row['feedback']+'\n'+detail)
                row.update(elapsed_seconds=clock()-tick, failure_category=category)
                with (directory/'trajectory.jsonl').open('a') as log:
                    log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                count+=row['response_received']; failures.append(category); sources.append(row['failure_source'])
                if invalid: break
                messages.append(dict(role='user',content=row['feedback']))
                if reason == 'timeout': break
            final = None
            if best is not None and valid:
                wait_before = gpu_wait()
                try:
                    # Reserved, bounded final evaluation; never fed back into the conversation.
                    final = evaluator(best['code'],task,'hidden',feedback_level,eval_timeout)
                except Exception as exc:
                    final = dict(passed=False,score=None,sol_ratios=[],custom_kernel=None,
                                 failures=['hidden_evaluation_error'],
                                 failure_source='unknown' if isinstance(exc,TimeoutError) else exception_source(exc),
                                 error=str(exc))
                    final.update(getattr(evaluator, 'last_metadata', {}))
                final['gpu_wait_seconds'] = gpu_wait()-wait_before
                contended_count += final.get('measurement_contended') is True
                final_source = final.get('failure_source') or combined_source([dict(failure_category=f) for f in final['failures']])
                sources.append(final_source)
                if final_source in ('infrastructure','unknown'):
                    valid=False
                    reason='infrastructure' if final_source=='infrastructure' else 'unknown_eval_failure'
                    stop_detail=final.get('error') or final.get('feedback') or ','.join(final['failures'])
        finally:
            os.chdir(original_cwd)
    summary = dict(run_id=run_id, task=task, config=config, model_adapter=type(model).__name__, commit=commit, dirty=dirty,
                   formal=formal, valid_for_analysis=valid, code_state=code_state, prompt_hashes=prompt_hashes,
                   served_models=sorted(served_models), immutable_model_version=None,
                   immutable_model_version_reason='The response model and fingerprint do not provide a guaranteed immutable version; no immutable version was supplied.',
                   pilot_config=pilot_config, pilot_config_text=pilot_config_text, pilot_run=pilot_run,
                   backend=backend, gpu=gpu, gpus=[gpu] if gpu is not None else (list(range(8)) if gpus is None else gpus),
                   max_gpu_wait_seconds=max_gpu_wait_seconds, gpu_wait_seconds=gpu_wait(),
                   measurement_contended_count=contended_count, active_elapsed_seconds=active_elapsed(),
                   call_timeout=call_timeout, failure_sources=sources,
                   failure_source=next((s for s in ('infrastructure','unknown','candidate') if s in sources),None),
                   requires_manual_review=bool(valid and best and final and final['passed'] and audit_flags(best['code'])),
                   rounds=count, max_rounds=rounds, seconds=seconds, eval_timeout=eval_timeout,
                   token_budget=token_budget,cost_budget=cost_budget,feedback_level=feedback_level,info_level=info_level,
                   stop_reason=reason,stop_detail=stop_detail,best_round=best['round'] if best else None,
                   passed=bool(valid and final and final['passed']),final=final,
                   final_sol_ratio=final['score'] if valid and final else None,
                   prompt_tokens=prompt_tokens if known else None,completion_tokens=completion_tokens if known else None,
                   total_tokens=prompt_tokens+completion_tokens if known else None,
                   reasoning_tokens=reasoning_tokens if reasoning_known else None,
                   answer_tokens=answer_tokens if answer_known else None,
                   estimated_cost=cost if known else None,usage_complete=known,
                   known_estimated_cost=cost, request_attempt_count=len(attempts),
                   failed_request_attempt_count=sum(a['status']=='failed' for a in attempts),
                   cost_note='可能有未计入的失败尝试费用' if any(
                       a['status']=='failed' and usage_cost(a['usage'],config) is None for a in attempts) else None,
                   failure_categories=failures,elapsed_seconds=clock()-started)
    (directory/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False))
    return directory, summary
