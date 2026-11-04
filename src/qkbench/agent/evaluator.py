"""Researcher-side evaluation transport. Only envelope['feedback'] reaches the model."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from qkbench.harness.environment import ROOT
from qkbench.harness.evaluate import evaluate
from qkbench.harness.feedback import feedback
from qkbench.harness.gpu_state import preflight
from qkbench.harness.audit import audit_flags
from qkbench.harness.failures import EvaluationFailure, exception_record


def envelope(result, level):
    workloads = result['workloads']
    ratios = [w.get('sol_ratio') for w in workloads]
    eligible = bool(ratios) and all(w.get('score_eligible') for w in workloads)
    score = math.exp(sum(math.log(r) for r in ratios)/len(ratios)) if eligible else None
    return dict(feedback=feedback(result, level), passed=result['summary']['passed'],
                score=score, sol_ratios=ratios, custom_kernel=result.get('custom_kernel'),
                failures=sorted(result['summary']['failure_counts']), result_path=result['result_path'],
                environment=result['environment'], failure_source=result.get('failure_source'),
                audit_flags=result.get('audit_flags', []), requires_manual_review=result.get('requires_manual_review', False))


class Evaluator:
    def __init__(self, directory, *, backend='local', gpu=0, remote_root='kernel-agent-bench', call_timeout=120):
        self.directory = Path(directory).resolve()
        self.backend, self.gpu, self.remote_root = backend, gpu, remote_root
        self.call_timeout = call_timeout

    def __call__(self, code, task, split, level, timeout):
        payload = dict(code=code, task=task, split=split, level=level, call_timeout=self.call_timeout,
                       measure=self.backend == 'h100', device='cuda' if self.backend == 'h100' else 'cpu')
        command = [sys.executable, '-m', 'qkbench.agent.evaluator', '--output', str(self.directory/'evaluations')]
        if self.backend == 'h100':
            # Configured SSH alias; no API key, results or cache is copied to the agent workspace.
            destination = str(Path('results/agent_runs')/self.directory.name/'evaluations')
            remote = ('cd '+shlex.quote(self.remote_root)+' && CUDA_VISIBLE_DEVICES='+str(int(self.gpu))+
                      ' PYTHONPATH=src timeout --signal=INT --kill-after=5 '+str(max(1,int(timeout)))+
                      ' ~/miniconda3/envs/qkbench/bin/python -m qkbench.agent.evaluator --output '+shlex.quote(destination))
            command = ['ssh', '-o', 'BatchMode=yes', 'h100', remote]
        else:
            command = ['timeout', '--signal=INT', '--kill-after=5', str(max(1,int(timeout))), *command]
        env = {k:v for k,v in os.environ.items() if k in ('PATH','HOME','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','SSH_AUTH_SOCK')}
        env.update(PYTHONPATH=str(ROOT/'src'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        try:
            response = subprocess.run(command, input=json.dumps(payload), capture_output=True, text=True,
                                      timeout=timeout+10, env=env, cwd='/tmp')
            if response.returncode in (124, 137):
                raise EvaluationFailure('evaluation_timeout', 'unknown', 'Evaluation deadline reached')
            if response.returncode:
                source = 'unknown' if response.returncode < 0 or 'QKBENCH_HARNESS_STARTED' in response.stderr else 'infrastructure'
                raise EvaluationFailure('transport_error', source, f'Evaluation process exited {response.returncode}: {response.stderr}')
            try:
                return json.loads(response.stdout)
            except (ValueError, TypeError):
                raise EvaluationFailure('transport_error', 'infrastructure', 'Evaluator returned no valid JSON') from None
        except subprocess.TimeoutExpired:
            raise EvaluationFailure('evaluation_timeout', 'unknown', 'Evaluation deadline reached') from None
        except OSError as exc:
            raise EvaluationFailure('transport_error', 'infrastructure', str(exc)) from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    output = args.output.resolve()
    print('QKBENCH_HARNESS_STARTED', file=sys.stderr, flush=True)
    try:
        if request['measure']:
            state = preflight()
            output.mkdir(parents=True, exist_ok=True)
            (output/'preflight.json').write_text(json.dumps(state))
        with tempfile.TemporaryDirectory(prefix='qkbench-submission-') as workspace:
            candidate = Path(workspace)/'solution.py'
            candidate.write_text(request['code'])
            result = evaluate(request['task'], candidate, request['split'], request['device'],
                              measure=request['measure'], output_dir=output, timeout=request['call_timeout'],
                              include_baselines=False, audit_submission=True)
        response = envelope(result, request['level'])
    except Exception as exc:
        failure = exception_record(exc, device=request['device'])
        response = dict(passed=False, score=None, failures=[failure['failure_category']], feedback=None,
                        **failure, audit_flags=audit_flags(request['code']))
        output.mkdir(parents=True, exist_ok=True)
        (output/'failure.json').write_text(json.dumps(response, indent=2))
    print(json.dumps(response, allow_nan=False))


if __name__ == '__main__':
    main()
