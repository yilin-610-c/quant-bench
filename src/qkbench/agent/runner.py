"""One conversation, one candidate per round; no model filesystem tools."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from uuid import uuid4
from .model import ModelError
from qkbench.harness.environment import ROOT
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


def run(model, evaluator_factory, config, task='c2', *, output='results/agent_runs',
        rounds=8, seconds=1800, token_budget=None, cost_budget=None,
        feedback_level='standard', info_level='I0', eval_timeout=600, clock=time.monotonic):
    if (rounds < 1 or not math.isfinite(seconds) or seconds <= 0
            or not math.isfinite(eval_timeout) or eval_timeout <= 0 or feedback_level not in ('minimal','standard')):
        raise ValueError('Invalid round/time/feedback settings')
    if cost_budget is not None and (not math.isfinite(cost_budget) or cost_budget <= 0):
        raise ValueError('cost_budget must be finite and positive')
    if token_budget is not None and (type(token_budget) is not int or token_budget < 1):
        raise ValueError('token_budget must be a positive integer or None')
    messages = initial_messages(task, info_level)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid4().hex[:8]
    directory = Path(output).resolve()/run_id
    directory.mkdir(parents=True)
    (directory/'trajectory.jsonl').touch()
    evaluator = evaluator_factory(directory)
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git','status','--porcelain'], cwd=ROOT, text=True).strip())
    started = clock()
    prompt_tokens = completion_tokens = 0
    cost, known = 0., True
    best = None
    failures, count, reason = [], 0, 'round_limit'
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='qkbench-agent-') as work:
        # Model work is never rooted in a repository or results hierarchy.
        os.chdir(work)
        try:
            for number in range(1, rounds+1):
                remaining = seconds-(clock()-started)
                if remaining <= 0: reason='timeout'; break
                if ((token_budget is not None and prompt_tokens+completion_tokens >= token_budget)
                        or (cost_budget is not None and cost >= cost_budget)):
                    reason='budget'; break
                row = dict(round=number, prompt_summary=[dict(role=m['role'], characters=len(m['content'])) for m in messages],
                           reply=None, code=None, feedback=None, usage=None, finish_reason=None)
                protocol_notes = []
                tick = clock()
                category, verdict = None, None
                try:
                    limit = config['max_tokens'] if token_budget is None else min(
                        config['max_tokens'], token_budget-prompt_tokens-completion_tokens)
                    reply, usage, finish_reason = model(messages, remaining, limit)
                    row.update(reply=reply, usage=usage, finish_reason=finish_reason)
                    if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0 for k in ('prompt_tokens','completion_tokens')):
                        known=False
                    else:
                        prompt_tokens+=usage['prompt_tokens']; completion_tokens+=usage['completion_tokens']
                        cost+=(usage['prompt_tokens']*config['input_price_per_million']+usage['completion_tokens']*config['output_price_per_million'])/1e6
                    if finish_reason == 'length':
                        n = usage.get('completion_tokens') if isinstance(usage, dict) else None
                        position = f'{n} tokens' if type(n) is int and n >= 0 else 'an unknown token count'
                        protocol_notes.append(f'Your reply was truncated at {position}. Please output only the complete code.')
                    if reply is None: reply = ''  # Thinking may exhaust the output budget before content.
                    if not isinstance(reply, str): raise ValueError('Non-text response')
                    messages.append(dict(role='assistant',content=reply))
                    try:
                        row['code'] = extract_code(reply, row)
                    except ValueError as exc:
                        category='code_extraction'
                        row['extraction_error'] = str(exc)
                        protocol_notes.append(str(exc))
                    if row['code'] is not None:
                        left = seconds-(clock()-started)
                        if left <= 0: raise TimeoutError
                        verdict = evaluator(row['code'],task,'dev',feedback_level,min(left,eval_timeout))
                        row['feedback'] = verdict['feedback']
                        category = ','.join(verdict['failures']) or None
                        score = verdict['score']
                        if verdict['passed'] and (best is None or (score is not None and (best['score'] is None or score > best['score']))):
                            best = dict(round=number,code=row['code'],score=score)
                            (directory/'best.py').write_text(row['code'])
                except TimeoutError:
                    category='timeout'; reason='timeout'
                except Exception as exc:
                    category='model_error' if row['reply'] is None else 'evaluation_error'
                    reason=category
                    row['controller_error'] = str(exc) if isinstance(exc,ModelError) else type(exc).__name__
                if row['usage'] is None:
                    known=False  # A failed request may still have incurred provider charges.
                if row['feedback'] is None:
                    row['feedback'] = failure_feedback(category, feedback_level)
                if protocol_notes:
                    detail = '\n'.join(protocol_notes)
                    row['feedback'] = (json.dumps(json.loads(row['feedback']) | {'protocol_detail':detail}, ensure_ascii=False)
                                       if feedback_level == 'minimal' else row['feedback']+'\n'+detail)
                row.update(elapsed_seconds=clock()-tick, failure_category=category)
                with (directory/'trajectory.jsonl').open('a') as log:
                    log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                count+=1; failures.append(category)
                messages.append(dict(role='user',content=row['feedback']))
                if reason in ('timeout','model_error','evaluation_error'): break
            final = None
            if best is not None:
                try:
                    # Reserved, bounded final evaluation; never fed back into the conversation.
                    final = evaluator(best['code'],task,'hidden',feedback_level,eval_timeout)
                except Exception as exc:
                    final = dict(passed=False,score=None,sol_ratios=[],custom_kernel=None,
                                 failures=['hidden_timeout' if isinstance(exc,TimeoutError) else 'hidden_evaluation_error'])
        finally:
            os.chdir(original_cwd)
    summary = dict(run_id=run_id, task=task, config=config, model_adapter=type(model).__name__, commit=commit, dirty=dirty,
                   rounds=count, max_rounds=rounds, seconds=seconds, eval_timeout=eval_timeout,
                   token_budget=token_budget,cost_budget=cost_budget,feedback_level=feedback_level,info_level=info_level,
                   stop_reason=reason,best_round=best['round'] if best else None,
                   passed=final['passed'] if final else False,final=final,
                   final_sol_ratio=final['score'] if final else None,
                   prompt_tokens=prompt_tokens if known else None,completion_tokens=completion_tokens if known else None,
                   total_tokens=prompt_tokens+completion_tokens if known else None,
                   estimated_cost=cost if known else None,usage_complete=known,
                   failure_categories=failures,elapsed_seconds=clock()-started)
    (directory/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False))
    return directory, summary
