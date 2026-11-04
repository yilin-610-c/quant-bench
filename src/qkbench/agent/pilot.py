"""Fixed sequential pilot settings and code provenance; no retries."""
import json
import math
import os
from pathlib import Path
import subprocess
from qkbench.harness.environment import ROOT


def load_pilot(path):
    text = Path(path).read_text()
    pilot = json.loads(text)
    required = {'pilot_id', 'task', 'agent_config', 'runs', 'rounds', 'seconds_per_run',
                'cost_soft_cap_usd', 'eval_timeout', 'call_timeout', 'feedback_level',
                'info_level', 'backend', 'hidden_rule', 'infrastructure_policy'}
    if set(pilot)-{'gpus','max_gpu_wait_seconds'} != required:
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


def run_batch(pilot, text, model_factory, evaluator_factory, config, **options):
    from .runner import run
    results = []
    settings = dict(task=pilot['task'], rounds=pilot['rounds'], seconds=pilot['seconds_per_run'],
                    token_budget=None, cost_budget=pilot['cost_soft_cap_usd'], eval_timeout=pilot['eval_timeout'],
                    call_timeout=pilot['call_timeout'], feedback_level=pilot['feedback_level'],
                    info_level=pilot['info_level'], backend=pilot['backend'], gpus=pilot['gpus'],
                    max_gpu_wait_seconds=pilot['max_gpu_wait_seconds'])
    for index in range(1, pilot['runs']+1):
        print(f"Pilot {pilot['pilot_id']}: run {index}/{pilot['runs']}", flush=True)
        directory, summary = run(model_factory(), evaluator_factory, config, **(options | settings),
                                 pilot_config=pilot, pilot_config_text=text, pilot_run=index)
        results.append((directory, summary))
        print(directory, summary['stop_reason'], flush=True)
        if not summary['valid_for_analysis']:
            print(f"Pilot batch stopped: {summary['stop_reason']}: {summary['stop_detail']}; rerun this entire attempt after resolving the failure.", flush=True)
            break
    return results
