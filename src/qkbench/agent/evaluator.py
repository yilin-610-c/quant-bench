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
import time
from qkbench.harness.environment import ROOT
from qkbench.harness.evaluate import evaluate
from qkbench.harness.feedback import feedback
from qkbench.harness.gpu_state import preflight, snapshot, inventory, idle, GpuBusyError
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
    def __init__(self, directory, *, backend='local', gpu=None, gpus=None, max_gpu_wait_seconds=7200,
                 remote_root='kernel-agent-bench', call_timeout=120):
        self.directory = Path(directory).resolve()
        self.backend, self.gpu, self.remote_root = backend, gpu, remote_root
        self.call_timeout = call_timeout
        self.gpus = [gpu] if gpu is not None else list(range(8)) if gpus is None else list(gpus)
        self.max_gpu_wait_seconds = max_gpu_wait_seconds
        self.gpu_wait_seconds = 0.
        self.last_metadata = {}

    def _env(self):
        env = {k:v for k,v in os.environ.items() if k in ('PATH','HOME','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','SSH_AUTH_SOCK')}
        return env | dict(PYTHONPATH=str(ROOT/'src'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

    def _inventory(self):
        try:
            response = subprocess.run(['ssh','-o','BatchMode=yes','h100','nvidia-smi -q -x'],
                capture_output=True, text=True, timeout=30, check=True, env=self._env(), cwd='/tmp')
            return inventory(response.stdout)
        except Exception as exc:
            raise EvaluationFailure('gpu_query_error', 'infrastructure',
                                    f'GPU availability query failed ({type(exc).__name__})') from None

    def __call__(self, code, task, split, level, timeout):
        self.last_metadata = dict(gpu=None, gpu_state=None, gpu_wait_seconds=0., measurement_contended=False)
        if self.backend != 'h100':
            return self._evaluate(code, task, split, level, timeout, None, 0.)
        waited, retry = 0., False
        try:
            while True:
                if retry:
                    remaining = self.max_gpu_wait_seconds-waited
                    if remaining <= 0:
                        raise EvaluationFailure('gpu_wait_timeout', 'infrastructure', 'No idle GPU within the waiting limit')
                    print(f'Waiting for an idle GPU among {self.gpus}; waited {waited:.1f}s; next query in {min(300,remaining):.1f}s', flush=True)
                    tick = time.monotonic()
                    try: time.sleep(min(300, remaining))
                    finally: waited += time.monotonic()-tick
                tick = time.monotonic()
                try: states = {s['gpu']:s for s in self._inventory()}
                finally:
                    if retry: waited += time.monotonic()-tick
                if retry and waited > self.max_gpu_wait_seconds:
                    raise EvaluationFailure('gpu_wait_timeout', 'infrastructure', 'GPU waiting limit exceeded')
                if not any(g in states for g in self.gpus):
                    raise EvaluationFailure('gpu_query_error', 'infrastructure', 'Configured GPUs do not exist')
                selected = next((states[g] for g in self.gpus if g in states and idle(states[g])), None)
                if selected is None:
                    if not retry: waited += time.monotonic()-tick
                    retry = True
                    continue
                self.last_metadata.update(gpu=selected['gpu'], gpu_state=dict(selection=selected,before=None,after=None))
                tick = time.monotonic()
                response = self._evaluate(code, task, split, level, timeout, selected['gpu'], waited)
                if not response.get('gpu_busy'):
                    response['gpu_state'] = (response.get('gpu_state') or {}) | dict(selection=selected)
                    self.last_metadata.update({k:response[k] for k in self.last_metadata if k in response})
                    return response
                # The endpoint refused before running candidate code; no completed evaluation is repeated.
                waited += time.monotonic()-tick
                retry = True
        finally:
            self.gpu_wait_seconds += waited
            self.last_metadata['gpu_wait_seconds'] = waited

    def _evaluate(self, code, task, split, level, timeout, gpu, waited):
        payload = dict(code=code, task=task, split=split, level=level, call_timeout=self.call_timeout,
                       gpu=gpu, gpu_wait_seconds=waited,
                       measure=self.backend == 'h100', device='cuda' if self.backend == 'h100' else 'cpu')
        command = [sys.executable, '-m', 'qkbench.agent.evaluator', '--output', str(self.directory/'evaluations')]
        if self.backend == 'h100':
            # Configured SSH alias; no API key, results or cache is copied to the agent workspace.
            destination = str(Path('results/agent_runs')/self.directory.name/'evaluations')
            remote = ('cd '+shlex.quote(self.remote_root)+' && CUDA_VISIBLE_DEVICES='+str(gpu)+
                      ' PYTHONPATH=src timeout --signal=INT --kill-after=5 '+str(max(1,int(timeout)))+
                      ' ~/miniconda3/envs/qkbench/bin/python -m qkbench.agent.evaluator --output '+shlex.quote(destination))
            command = ['ssh', '-o', 'BatchMode=yes', 'h100', remote]
        else:
            command = ['timeout', '--signal=INT', '--kill-after=5', str(max(1,int(timeout))), *command]
        env = self._env()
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
    before, result = None, None
    try:
        if request['measure']:
            state = preflight()
            before = state['before']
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
        if isinstance(exc, GpuBusyError): before = exc.state
        failure = exception_record(exc, device=request['device'])
        response = dict(passed=False, score=None, failures=[failure['failure_category']], feedback=None,
                        **failure, audit_flags=audit_flags(request['code']), gpu_busy=isinstance(exc,GpuBusyError))
    after = snapshot(request['device']) if request['measure'] else None
    count = (after or {}).get('other_compute_processes')
    contended = (count > 0 if count is not None else None) if request['measure'] else False
    metadata = dict(gpu=request.get('gpu'), gpu_state=dict(before=before, after=after),
                    gpu_wait_seconds=request.get('gpu_wait_seconds',0.), measurement_contended=contended)
    response.update(metadata)
    if result is not None:
        result.update(metadata)
        if request['measure'] and contended is not False:
            # Freeze public feedback first; only researcher-side timing eligibility changes.
            response.update(score=None, sol_ratios=[None]*len(result['workloads']))
            for workload in result['workloads']:
                workload.update(raw_sol_ratio=workload.get('sol_ratio'), sol_ratio=None, score_eligible=False)
        Path(result['result_path']).write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    else:
        output.mkdir(parents=True, exist_ok=True)
        (output/'failure.json').write_text(json.dumps(response, indent=2))
    print(json.dumps(response, allow_nan=False))


if __name__ == '__main__':
    main()
