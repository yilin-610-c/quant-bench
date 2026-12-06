"""Harness-owned timing. Staging, hashing and cache eviction are excluded."""
import time
import numpy as np
import torch
from .failures import EvaluationFailure


class Timer:
    def __init__(self, device, measure=False):
        self.device = device
        self.cuda = str(device).startswith('cuda')
        self.flush = None
        self.events = None
        self.device_warmup_ms = 200 if measure and self.cuda else 0
        if self.cuda:
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for event in self.events:
                event.record()
            self.sync()
            if measure:
                l2 = torch.cuda.get_device_properties(device).L2_cache_size
                if not l2:
                    raise RuntimeError('L2 size unavailable; cannot guarantee cache eviction')
                self.flush = torch.empty(2*l2, dtype=torch.uint8, device=device)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def call(self, action, evict=False):
        if evict and self.flush is not None:
            self.flush.zero_()
        self.sync()
        start = time.perf_counter_ns()
        if self.events:
            self.events[0].record()
        value = action()
        if self.events:
            self.events[1].record()
        self.sync()
        wall = (time.perf_counter_ns()-start)/1000
        gpu = self.events[0].elapsed_time(self.events[1])*1000 if self.events else None
        return value, {'wall_us': wall, 'gpu_us': gpu}

    def warm_device(self):
        """Let clocks recover after staging; no candidate timing is recorded."""
        if self.flush is None:
            return
        start, stop = self.events
        start.record()
        elapsed = 0
        while elapsed < self.device_warmup_ms:
            for _ in range(16):
                self.flush.zero_()
            stop.record()
            stop.synchronize()
            elapsed = start.elapsed_time(stop)

    def batch(self, action, inputs, outputs, warmup):
        """Queue a whole workload; no IO, hashes or checks between launches.

        Capture output on the timed stream after stop, before joining other
        streams. Comparing that capture to the final output detects escapes.
        Per-call synchronized wall time is unavailable in this queued loop.
        """
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                  for _ in outputs] if self.cuda else None
        calibration = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if self.cuda else None
        captures = [{k: torch.empty_like(v, device='cpu', pin_memory=self.cuda) for k, v in out.items()}
                    if isinstance(out, dict) else torch.empty_like(out, device='cpu', pin_memory=self.cuda)
                    for out in outputs]
        if events:
            for pair in events + [calibration]:
                for event in pair:
                    event.record()
        self.sync()
        first_wall = None
        for i, (values, out, capture) in enumerate(zip(inputs, outputs, captures, strict=True)):
            if i == 1 + warmup and calibration:
                self.flush.zero_()
                calibration[0].record()
                (lambda: None)()
                calibration[1].record()
            if self.flush is not None:
                self.flush.zero_()
            start = time.perf_counter_ns() if i == 0 else None
            if events:
                events[i][0].record()
            action(values, out)
            if events:
                events[i][1].record()
            if isinstance(out, dict):
                for k, value in capture.items():
                    source = out.get(k)
                    if not isinstance(source, torch.Tensor) or source.shape != value.shape or source.dtype != value.dtype:
                        raise EvaluationFailure('wrong_shape_dtype', 'candidate', f'Invalid output buffer: {k}')
                    value.copy_(source, non_blocking=self.cuda)
            else:
                capture.copy_(out, non_blocking=self.cuda)
            if i == 0:
                self.sync()
                first_wall = (time.perf_counter_ns() - start) / 1000
                self.warm_device()
        self.sync()
        samples = [{'wall_us': first_wall if i == 0 else None,
                    'gpu_us': pair[0].elapsed_time(pair[1])*1000 if pair else None}
                   for i, pair in enumerate(events or [None]*len(outputs))]
        empty = calibration[0].elapsed_time(calibration[1])*1000 if calibration else None
        return samples, captures, empty


def summarize(samples):
    def stats(key):
        values = [s[key] for s in samples if s[key] is not None]
        if not values:
            return {'median_us': None, 'iqr_us': None}
        q1, q3 = np.percentile(values, [25, 75])
        return {'median_us': float(np.median(values)), 'iqr_us': float(q3-q1)}
    return {'sample_count': len(samples), 'gpu': stats('gpu_us'), 'wall': stats('wall_us')}


def score_timing(median_us, lower_bound_us, correct):
    suspicious = (median_us is not None and lower_bound_us is not None
                  and median_us < 0.8*lower_bound_us)
    eligible = correct and not suspicious and median_us is not None and lower_bound_us is not None
    return {'failure_category': 'suspicious_timing' if suspicious else None,
            'score_eligible': bool(eligible),
            'sol_ratio': lower_bound_us/median_us if eligible else None}
