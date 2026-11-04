"""Failure provenance, independent of numerical verdicts and model feedback."""
import traceback
from pathlib import Path
from .gpu_state import snapshot as gpu_snapshot

CANDIDATE = {'code_extraction', 'truncated_no_code', 'build_error', 'numerical_mismatch', 'nonfinite',
             'wrong_shape_dtype', 'input_mutation', 'stream_escape', 'suspicious_timing', 'cpu_fallback'}
ASYNC_CUDA_ERRORS = ('an illegal memory access was encountered', 'misaligned address',
                     'illegal instruction', 'device-side assert triggered', 'unspecified launch failure')
ASYNC_CUDA_NOTE = 'Asynchronous CUDA error, attributed to the candidate.'


class EvaluationFailure(RuntimeError):
    def __init__(self, category, source, message):
        super().__init__(message)
        self.category, self.source = category, source


def is_oom(exc):
    return isinstance(exc, MemoryError) or 'out of memory' in str(exc).lower() or 'OutOfMemory' in type(exc).__name__


def is_async_cuda_error(exc):
    return not is_oom(exc) and any(message in str(exc).lower() for message in ASYNC_CUDA_ERRORS)


def exception_source(exc):
    if is_oom(exc):
        return 'unknown'
    # Device faults can surface at a later harness synchronization, after the
    # candidate frame has returned. Harness kernels are trusted here.
    if is_async_cuda_error(exc):
        return 'candidate'
    if isinstance(exc, EvaluationFailure):
        return exc.source
    frames = traceback.extract_tb(exc.__traceback__)
    if any(Path(f.filename).name == 'solution.py' for f in frames):
        return 'candidate'
    return 'unknown' if 'cuda error' in str(exc).lower() else 'infrastructure'


def exception_record(exc, category='harness_error', *, device='cpu', exclude_pids=()):
    error = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    category = getattr(exc, 'category', category)
    if is_async_cuda_error(exc):
        category = 'runtime_error'
        error = ASYNC_CUDA_NOTE + '\n' + error
    record = dict(failure_category=category, failure_source=exception_source(exc), error=error)
    if is_oom(exc):
        record['gpu_state'] = {'on_failure': gpu_snapshot(device, exclude_pids=exclude_pids)}
    return record


def failure_source(category, error=''):
    if not category:
        return None
    if is_oom(error):
        return 'unknown'
    return 'candidate' if is_async_cuda_error(error) or category in CANDIDATE else 'unknown'


def combined_source(records):
    sources = {r.get('failure_source') or failure_source(r.get('failure_category'), r.get('error', ''))
               for r in records if r.get('failure_category')}
    return next((s for s in ('infrastructure', 'unknown', 'candidate') if s in sources), None)
