"""Harness-owned timing. Staging, hashing and cache eviction are excluded."""
import time
import numpy as np
import torch


class Timer:
    def __init__(self, device, measure=False):
        self.device = device
        self.cuda = str(device).startswith('cuda')
        self.flush = None
        self.events = None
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
        # Join every stream before the stop event, regardless of solution declarations.
        self.sync()
        if self.events:
            self.events[1].record()
            self.events[1].synchronize()
        wall = (time.perf_counter_ns()-start)/1000
        gpu = self.events[0].elapsed_time(self.events[1])*1000 if self.events else None
        return value, {'wall_us': wall, 'gpu_us': gpu}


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
