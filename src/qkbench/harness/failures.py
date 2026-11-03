"""Failure provenance, independent of numerical verdicts and model feedback."""
import traceback
from pathlib import Path

CANDIDATE = {'code_extraction', 'build_error', 'numerical_mismatch', 'nonfinite',
             'wrong_shape_dtype', 'input_mutation', 'stream_escape', 'suspicious_timing', 'cpu_fallback'}


class EvaluationFailure(RuntimeError):
    def __init__(self, category, source, message):
        super().__init__(message)
        self.category, self.source = category, source


def exception_source(exc):
    if isinstance(exc, EvaluationFailure):
        return exc.source
    if isinstance(exc, MemoryError) or 'out of memory' in str(exc).lower() or 'OutOfMemory' in type(exc).__name__:
        return 'unknown'
    frames = traceback.extract_tb(exc.__traceback__)
    if any(Path(f.filename).name == 'solution.py' for f in frames):
        return 'candidate'
    return 'unknown' if 'cuda error' in str(exc).lower() else 'infrastructure'


def failure_source(category, error=''):
    if not category:
        return None
    if 'out of memory' in error.lower():
        return 'unknown'
    return 'candidate' if category in CANDIDATE else 'unknown'


def combined_source(records):
    sources = {r.get('failure_source') or failure_source(r.get('failure_category'), r.get('error', ''))
               for r in records if r.get('failure_category')}
    return next((s for s in ('infrastructure', 'unknown', 'candidate') if s in sources), None)
