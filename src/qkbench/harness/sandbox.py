"""A sequential subprocess with a bounded input-only file protocol."""
import ast
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import numpy as np
from .failures import EvaluationFailure

SRC = Path(__file__).resolve().parents[2]


def clean_environment(directory):
    allowed = ('PATH', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'LD_LIBRARY_PATH', 'SYSTEMROOT')
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    # Tools installed next to the interpreter (e.g. ninja for CUDA C++ extensions)
    # must be found even when Python is invoked by absolute path.
    env['PATH'] = os.pathsep.join(filter(None, (str(Path(sys.executable).parent), env.get('PATH'))))
    env.update(HOME=str(directory), TMPDIR=str(directory), PYTHONPATH=str(directory/'runtime'),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               TRITON_CACHE_DIR=str(directory/'triton_cache'))
    return env


def validate_solution(path):
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [x.name for x in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            if any(part in ('reference', 'oracle', 'expectations') for name in names for part in name.split('.')):
                raise ValueError('Solution cannot import reference/oracle implementations')


class Session:
    def __init__(self, solution_path, device='cpu', timeout=120, *, include_baselines=False):
        self.solution_path = Path(solution_path).resolve()
        self.device, self.timeout = device, timeout
        self.include_baselines = include_baselines
        self.process = None

    def __enter__(self):
        try:
            validate_solution(self.solution_path)
        except (SyntaxError, ValueError) as exc:
            raise EvaluationFailure('build_error', 'candidate', str(exc)) from exc
        self.temp = tempfile.TemporaryDirectory(prefix='qkbench-')
        self.directory = Path(self.temp.name)
        shutil.copyfile(self.solution_path, self.directory/'solution.py')
        # A regular package shadows any editable installation. No tasks, oracle,
        # generators, parent evaluator or cached answers enter the import path.
        package = self.directory/'runtime/qkbench'
        (package/'harness').mkdir(parents=True)
        for name in ('__init__.py', 'types.py', 'harness/__init__.py', 'harness/worker.py', 'harness/timing.py', 'harness/memory.py', 'harness/gpu_state.py', 'harness/diagnostics.py', 'harness/failures.py'):
            shutil.copyfile(SRC/'qkbench'/name, package/name)
        if self.include_baselines:
            shutil.copytree(SRC/'qkbench/baselines', package/'baselines', ignore=shutil.ignore_patterns('__pycache__'))
        self.log = (self.directory/'stderr.log').open('w+')
        self.process = subprocess.Popen(
            [sys.executable, '-m', 'qkbench.harness.worker', self.device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
            cwd=self.directory, env=clean_environment(self.directory), start_new_session=True)
        return self

    def request(self, message):
        self.process.stdin.write(json.dumps(message)+'\n')
        self.process.stdin.flush()
        if not select.select([self.process.stdout], [], [], self.timeout)[0]:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
            source = 'candidate' if message['action'] in ('prepare', 'run') else 'unknown'
            raise EvaluationFailure('timeout', source, f"Worker {message['action']} exceeded {self.timeout}s")
        line = self.process.stdout.readline()
        if not line:
            self.log.flush(); self.log.seek(0)
            raise EvaluationFailure('worker_exit', 'unknown', 'Worker exited: '+self.log.read())
        return json.loads(line)

    def prepare(self, weights, static_spec, measure=False):
        self.outputs = static_spec.get('outputs')
        self.input_dtypes = static_spec.get('input_dtypes', {})
        for name in ('inputs.npz', 'output.npy', 'batch.npz', 'outputs.npz'):
            (self.directory/name).unlink(missing_ok=True)
        np.savez(self.directory/'weights.npz', **weights)
        return self.request({'action': 'prepare', 'static_spec': static_spec, 'measure': measure})

    def call(self, inputs, evict=False):
        # Created only AFTER prepare returns. No expected/seed/case names are sent.
        self.validate_inputs(inputs)
        np.savez(self.directory/'inputs.npz', **inputs)
        response = self.request({'action': 'run', 'evict': evict})
        output = None
        if response['ok']:
            if self.outputs is not None:
                with np.load(self.directory/'outputs.npz', allow_pickle=False) as arrays:
                    output = {s['name']: arrays[s['name']] for s in self.outputs}
            else:
                output = np.load(self.directory/'output.npy', allow_pickle=False)
        return response, output

    def validate_inputs(self, inputs):
        for name, dtype in self.input_dtypes.items():
            if dtype == 'bfloat16':
                x = inputs[name]
                if x.dtype != np.float32 or not np.isfinite(x).all() or np.any(x.view(np.uint32) & 0xffff):
                    raise ValueError('BF16 payload must be finite, exactly representable float32')

    def release(self):
        return self.request({'action': 'release'})

    def batch(self, inputs, warmup=5):
        for values in inputs:
            self.validate_inputs(values)
        np.savez(self.directory/'batch.npz', **{f'{i}/{k}': v for i, values in enumerate(inputs)
                                               for k, v in values.items()})
        response = self.request({'action': 'batch', 'count': len(inputs),
                                 'keys': list(inputs[0]), 'warmup': warmup})
        outputs = []
        if response['ok']:
            with np.load(self.directory/'outputs.npz', allow_pickle=False) as arrays:
                outputs = ([{s['name']: arrays[f"{i}/{s['name']}"] for s in self.outputs} for i in range(len(inputs))]
                           if self.outputs is not None else [arrays[str(i)] for i in range(len(inputs))])
        return response, outputs

    def __exit__(self, *exc):
        if self.process is not None:
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
            self.process.stdin.close(); self.process.stdout.close()
        self.log.close()
        self.temp.cleanup()
