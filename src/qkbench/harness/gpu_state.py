"""nvidia-smi observations outside timed regions; no persistent device identifiers."""
from contextlib import contextmanager
from datetime import datetime, timezone
import os
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
import torch


class GpuBusyError(RuntimeError):
    """Availability changed before candidate execution; safe to select again."""
    def __init__(self, message, state):
        super().__init__(message)
        self.state = state


def inventory(xml):
    """Parse a read-only nvidia-smi query without initializing CUDA or retaining UUIDs."""
    states = []
    for index, gpu in enumerate(ET.fromstring(xml).findall('gpu')):
        def number(path, unit):
            value = gpu.findtext(path, '')
            return int(value.split()[0]) if value.endswith(unit) else None
        processes = gpu.find('processes')
        visible = processes is not None and (processes.text or '').strip() not in ('N/A', 'Not Supported')
        states.append(dict(gpu=index, timestamp=datetime.now(timezone.utc).isoformat(),
                           process_count=len(processes.findall('process_info')) if visible else None,
                           gpu_utilization_percent=number('utilization/gpu_util', ' %'),
                           memory_used_mib=number('fb_memory_usage/used', ' MiB')))
    if not states:
        raise ValueError('No GPU observations returned')
    return states


def idle(state):
    return (state['process_count'] == 0 and state['gpu_utilization_percent'] == 0
            and state['memory_used_mib'] is not None and 0 <= state['memory_used_mib'] <= 16)


def snapshot(device='cuda', exclude_pids=()):
    result = dict(timestamp=datetime.now(timezone.utc).isoformat(), status='unavailable',
                  pstate=None, sm_clock_mhz=None, memory_clock_mhz=None,
                  max_sm_clock_mhz=None, max_memory_clock_mhz=None,
                  gpu_utilization_percent=None, memory_used_mib=None,
                  clocks_throttle_reasons=None, other_compute_processes=None)
    if not str(device).startswith('cuda'):
        return result | dict(status='not_measured', reason='CPU device')
    try:
        # CUDA properties already respect visible-device reordering (including UUID masks).
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        if not uuid.startswith('GPU-'):
            uuid = 'GPU-' + uuid
        xml = subprocess.check_output(['nvidia-smi', '-q', '-x', '-i', uuid],
                                      text=True, timeout=5, stderr=subprocess.DEVNULL)
        gpu = ET.fromstring(xml).find('gpu')
        if gpu is None or gpu.findtext('uuid') != uuid:
            raise ValueError('GPU mapping unavailable')
        def clock(path):
            value = gpu.findtext(path, '')
            return int(value.split()[0]) if value.endswith(' MHz') else None
        reasons = gpu.find('clocks_throttle_reasons')
        utilization = gpu.findtext('utilization/gpu_util', '')
        memory = gpu.findtext('fb_memory_usage/used', '')
        if reasons is None:
            reasons = gpu.find('clocks_event_reasons')
        processes = gpu.find('processes')
        excluded = {os.getpid(), *exclude_pids}
        count = None
        if processes is not None and (processes.text or '').strip() not in ('N/A', 'Not Supported'):
            count = sum(int(p.findtext('pid')) not in excluded
                        for p in processes.findall('process_info') if 'C' in p.findtext('type', ''))
        result.update(status='ok', pstate=gpu.findtext('performance_state'),
                      memory_used_mib=int(memory.split()[0]) if memory.endswith(' MiB') else None,
                      gpu_utilization_percent=int(utilization.split()[0]) if utilization.endswith(' %') else None,
                      sm_clock_mhz=clock('clocks/sm_clock'), memory_clock_mhz=clock('clocks/mem_clock'),
                      max_sm_clock_mhz=clock('max_clocks/sm_clock'),
                      max_memory_clock_mhz=clock('max_clocks/mem_clock'),
                      clocks_throttle_reasons=None if reasons is None else {
                          e.tag.replace('clocks_throttle_reason_', '').replace('clocks_event_reason_', ''): e.text
                          for e in reasons}, other_compute_processes=count)
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError, RuntimeError, ET.ParseError) as exc:
        # Subprocess exceptions contain the UUID in argv; never serialize them verbatim.
        result['reason'] = f'nvidia-smi observation unavailable ({type(exc).__name__})'
    return result


def rejection_reasons(state, loaded=True):
    reasons = []
    if state['status'] != 'ok':
        reasons.append(state.get('reason', 'GPU observation unavailable'))
    count = state['other_compute_processes']
    if count is None or count != 0:
        reasons.append(f'other compute processes: {count if count is not None else "unknown"}')
    if not loaded and (state.get('gpu_utilization_percent') or 0) > 0:
        reasons.append(f'GPU already active before preflight load: {state["gpu_utilization_percent"]}% utilization')
    if loaded:
        if state['pstate'] != 'P0':
            reasons.append(f'loaded pstate is {state["pstate"]}, required P0')
        sm, maximum = state['sm_clock_mhz'], state['max_sm_clock_mhz']
        if sm is None or maximum is None or maximum <= 0 or sm < .8 * maximum:
            reasons.append(f'loaded SM clock {sm} MHz, required >= 80% of {maximum} MHz')
    return reasons


@contextmanager
def sustained_load(device):
    stop, ready = threading.Event(), threading.Event()
    errors = []
    def run():
        try:
            with torch.cuda.device(device):
                a = torch.ones((2048, 2048), device=device, dtype=torch.float16)
                b, out = torch.ones_like(a), torch.empty_like(a)
                deadline = time.monotonic() + 10
                while not stop.is_set() and time.monotonic() < deadline:
                    torch.mm(a, b, out=out)
                    torch.cuda.synchronize(device)
                    ready.set()
        except Exception as exc:
            errors.append(exc)
            ready.set()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        if not ready.wait(10) or errors:
            raise RuntimeError('GPU preflight load failed') from (errors[0] if errors else None)
        time.sleep(.5)
        yield
        if errors or not thread.is_alive():
            raise RuntimeError('GPU preflight load stopped before sampling completed')
    finally:
        stop.set()
        thread.join(timeout=10)


def preflight(device='cuda'):
    before = snapshot(device)
    reasons = rejection_reasons(before, loaded=False)
    if reasons:
        if (before['other_compute_processes'] or 0) > 0 or (before.get('gpu_utilization_percent') or 0) > 0:
            raise GpuBusyError('GPU preflight refused: ' + '; '.join(reasons), before)
        raise RuntimeError('GPU preflight refused: ' + '; '.join(reasons))
    with sustained_load(device):
        loaded = [snapshot(device) for _ in range(3)]
    reasons = list(dict.fromkeys(reason for state in loaded for reason in rejection_reasons(state)))
    if reasons:
        if any((state['other_compute_processes'] or 0) > 0 for state in loaded):
            raise GpuBusyError('GPU preflight refused: ' + '; '.join(reasons), before)
        raise RuntimeError('GPU preflight refused: ' + '; '.join(reasons))
    return dict(before=before, under_load=loaded)
