"""Fixed sequential pilot settings, provenance and explicitly authorized restarts."""
from datetime import datetime, timezone
import json
import math
import os
import re
from pathlib import Path
import subprocess
from qkbench.harness.environment import ROOT


def load_pilot(path):
    text = Path(path).read_text()
    pilot = json.loads(text)
    required = {'pilot_id', 'task', 'agent_config', 'runs', 'rounds', 'seconds_per_run',
                'cost_soft_cap_usd', 'eval_timeout', 'call_timeout', 'feedback_level',
                'info_level', 'backend', 'hidden_rule', 'infrastructure_policy'}
    if set(pilot)-{'gpus','max_gpu_wait_seconds','budget_usd'} != required:
        raise ValueError('Pilot configuration requires: '+', '.join(sorted(required)))
    pilot.setdefault('gpus', list(range(8)))
    pilot.setdefault('max_gpu_wait_seconds', 7200)
    if (not isinstance(pilot['gpus'], list) or not pilot['gpus']
            or any(type(g) is not int or g < 0 for g in pilot['gpus'])
            or len(set(pilot['gpus'])) != len(pilot['gpus'])):
        raise ValueError('gpus must be a nonempty list of unique nonnegative integers')
    wait = pilot['max_gpu_wait_seconds']
    if type(wait) not in (int,float) or not math.isfinite(wait) or wait < 0:
        raise ValueError('max_gpu_wait_seconds must be finite and nonnegative')
    for key in ('runs', 'rounds'):
        if type(pilot[key]) is not int or pilot[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('seconds_per_run', 'cost_soft_cap_usd', 'eval_timeout', 'call_timeout'):
        if type(pilot[key]) not in (int, float) or not math.isfinite(pilot[key]) or pilot[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if 'budget_usd' in pilot and (type(pilot['budget_usd']) not in (int, float)
            or not math.isfinite(pilot['budget_usd']) or pilot['budget_usd'] <= 0):
        raise ValueError('budget_usd must be finite and positive')
    if (pilot['task'] not in ('c1','c2') or pilot['backend'] not in ('local','h100')
            or pilot['feedback_level'] not in ('minimal','standard') or pilot['info_level'] != 'I0'
            or pilot['hidden_rule'] != 'best_correct_dev_once'):
        raise ValueError('Unsupported pilot task/backend/feedback/info/hidden setting')
    for key in ('pilot_id', 'agent_config', 'infrastructure_policy'):
        if not isinstance(pilot[key], str) or not pilot[key].strip():
            raise ValueError(f'{key} must be a nonempty string')
    return pilot, text


def repository_state(remote=False):
    if remote:
        env = {k:v for k,v in os.environ.items() if k in ('PATH','HOME','SSH_AUTH_SOCK')}
        response = subprocess.run(['ssh','-o','BatchMode=yes','h100',
            'cd ~/kernel-agent-bench && git rev-parse HEAD && git status --porcelain'],
            capture_output=True, text=True, timeout=30, check=True, env=env)
        lines = response.stdout.splitlines()
        if not lines:
            raise ValueError('Remote repository returned no commit')
        return dict(commit=lines[0], dirty=bool(lines[1:]))
    return dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()))


def revisions(backend, formal_requested, allow_dirty):
    local = repository_state()
    remote = repository_state(remote=True) if formal_requested and backend == 'h100' else None
    if formal_requested and not allow_dirty:
        if local['dirty'] or (remote and (remote['dirty'] or remote['commit'] != local['commit'])):
            raise ValueError('Formal pilot requires clean, matching local and remote commits; --allow-dirty is debug only')
    return dict(local=local, remote=remote), formal_requested and not allow_dirty


def run_batch(pilot, text, model_factory, evaluator_factory, config, *, pilot_run=None, **options):
    from .runner import run
    results = []
    settings = dict(task=pilot['task'], rounds=pilot['rounds'], seconds=pilot['seconds_per_run'],
                    token_budget=None, cost_budget=pilot['cost_soft_cap_usd'], eval_timeout=pilot['eval_timeout'],
                    call_timeout=pilot['call_timeout'], feedback_level=pilot['feedback_level'],
                    info_level=pilot['info_level'], backend=pilot['backend'], gpus=pilot['gpus'],
                    max_gpu_wait_seconds=pilot['max_gpu_wait_seconds'])
    if pilot_run is not None and (type(pilot_run) is not int or not 1 <= pilot_run <= pilot['runs']):
        raise ValueError('pilot_run must select an existing pilot run')
    for index in ([pilot_run] if pilot_run is not None else range(1, pilot['runs']+1)):
        print(f"Pilot {pilot['pilot_id']}: run {index}/{pilot['runs']}", flush=True)
        directory, summary = run(model_factory(), evaluator_factory, config, **(options | settings),
                                 pilot_config=pilot, pilot_config_text=text, pilot_run=index)
        results.append((directory, summary))
        print(directory, summary['stop_reason'], flush=True)
        if not summary['valid_for_analysis']:
            print(f"Pilot batch stopped: {summary['stop_reason']}: {summary['stop_detail']}; rerun this entire attempt after resolving the failure.", flush=True)
            break
    return results


def run_supervised(pilot, text, model_factory, evaluator_factory, config, *, budget,
                   restarts_used, output, **options):
    """At most three lifetime restarts, with an optional authorized cost guard."""
    if not 0 <= restarts_used < 3:
        raise ValueError('Pilot restart authorization is missing or exhausted')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output/'supervision.json'
    if path.exists():
        raise ValueError('Existing supervision state must not be overwritten')
    total_budget = pilot.get('budget_usd', budget.limit if budget is not None else None)
    state = dict(pilot_id=pilot['pilot_id'], status='starting', restarts_used=restarts_used,
                 max_restarts=3, batches=[])
    def checkpoint():
        state.update(cost_bound_usd=budget.spent if budget is not None else None,
                     total_budget_usd=total_budget, total_budget_enforced=budget is not None,
                     updated_at=datetime.now(timezone.utc).isoformat())
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
        temp.replace(path)
    if budget is not None:
        budget.checkpoint = checkpoint
    results = []
    while state['restarts_used'] < 3:
        state['restarts_used'] += 1
        state['status'] = 'running'
        checkpoint()
        cost_note = f'cost bound ${budget.spent:.6f}' if budget is not None else 'total budget protection disabled'
        print(f"Pilot {pilot['pilot_id']} restart {state['restarts_used']}/3; configured budget USD {total_budget}; {cost_note}", flush=True)
        batch_output = output/f"restart-{state['restarts_used']}"
        try:
            results = run_batch(pilot, text, model_factory, evaluator_factory, config,
                                output=batch_output, **options)
        except (subprocess.SubprocessError, OSError) as exc:
            # SSH provenance checks can fail before run() creates its summary.
            # Preserve earlier runs in this batch and classify the startup fault.
            results = [(p.parent,json.loads(p.read_text())) for p in sorted(batch_output.glob('*/summary.json'))]
            failed = batch_output/'startup-failure'
            failed.mkdir(parents=True, exist_ok=True)
            summary = dict(valid_for_analysis=False, stop_reason='infrastructure',
                           failure_source='infrastructure', rounds=0,
                           stop_detail=f'Batch startup failed ({type(exc).__name__})')
            (failed/'summary.json').write_text(json.dumps(summary,indent=2))
            results.append((failed,summary))
        success = len(results) == pilot['runs'] and all(s['valid_for_analysis'] for _,s in results)
        state['batches'].append(dict(directories=[str(d) for d,_ in results], selected_for_report=success))
        if success:
            state['status'] = 'complete'
            break
        last = results[-1][1]
        detail = last.get('stop_detail') or last['stop_reason']
        state['last_failure'] = detail
        if last['stop_reason'] == 'pilot_budget' or re.search(r'HTTP 4\d\d', detail):
            state['status'] = 'requires_user'
        elif state['restarts_used'] == 3:
            state['status'] = 'restarts_exhausted'
        else:
            state['status'] = 'restarting'
        # Keep tracked code clean throughout formal runs; fold this into docs/LOG
        # when collecting results. Previous attempts remain available for audit.
        with (output/'LOG.md').open('a') as log:
            cost_note = f'费用保守上界 ${budget.spent:.6f}' if budget is not None else '费用见各 run 的 requests.jsonl'
            log.write(f"## {datetime.now(timezone.utc).isoformat()} {pilot['pilot_id']} 基础设施处理\n"
                      f"- 结果：{results[-1][0]}；{detail}\n"
                      f"- 处理：{state['status']}；已用重启 {state['restarts_used']}/3；{cost_note}。\n")
        checkpoint()
        if state['status'] != 'restarting':
            break
    checkpoint()
    print(f"Pilot supervisor: {state['status']}; {path}", flush=True)
    return results
