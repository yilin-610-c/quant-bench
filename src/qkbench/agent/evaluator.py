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


def envelope(result, level):
    workloads = result['workloads']
    ratios = [w.get('sol_ratio') for w in workloads]
    eligible = bool(ratios) and all(w.get('score_eligible') for w in workloads)
    score = math.exp(sum(math.log(r) for r in ratios)/len(ratios)) if eligible else None
    return dict(feedback=feedback(result, level), passed=result['summary']['passed'],
                score=score, sol_ratios=ratios, custom_kernel=result.get('custom_kernel'),
                failures=sorted(result['summary']['failure_counts']), result_path=result['result_path'],
                environment=result['environment'])


class Evaluator:
    def __init__(self, directory, *, backend='local', gpu=0, remote_root='kernel-agent-bench'):
        self.directory = Path(directory).resolve()
        self.backend, self.gpu, self.remote_root = backend, gpu, remote_root

    def __call__(self, code, task, split, level, timeout):
        payload = dict(code=code, task=task, split=split, level=level,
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
                raise TimeoutError('Evaluation deadline reached')
            if response.returncode:
                raise RuntimeError(f'Evaluation process exited {response.returncode}')
            return json.loads(response.stdout)
        except subprocess.TimeoutExpired:
            raise TimeoutError('Evaluation deadline reached') from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    output = args.output.resolve()
    if request['measure']:
        state = preflight()
        output.mkdir(parents=True, exist_ok=True)
        (output/'preflight.json').write_text(json.dumps(state))
    with tempfile.TemporaryDirectory(prefix='qkbench-submission-') as workspace:
        candidate = Path(workspace)/'solution.py'
        candidate.write_text(request['code'])
        result = evaluate(request['task'], candidate, request['split'], request['device'],
                          measure=request['measure'], output_dir=output)
    print(json.dumps(envelope(result, request['level']), allow_nan=False))


if __name__ == '__main__':
    main()
