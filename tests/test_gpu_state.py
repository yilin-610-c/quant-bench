"""GPU telemetry and preflight use mocked nvidia-smi, never real load."""
from contextlib import contextmanager
import json
import subprocess
from types import SimpleNamespace
import pytest
from qkbench.harness import gpu_state as gs


def xml(reasons='clocks_event_reasons', processes=''):
    return f'''<nvidia_smi_log><gpu><uuid>GPU-selected</uuid><performance_state>P0</performance_state>
    <clocks><sm_clock>1600 MHz</sm_clock><mem_clock>2600 MHz</mem_clock></clocks>
    <max_clocks><sm_clock>2000 MHz</sm_clock><mem_clock>2600 MHz</mem_clock></max_clocks>
    <utilization><gpu_util>0 %</gpu_util></utilization>
    <{reasons}><clocks_event_reason_sw_power_cap>Not Active</clocks_event_reason_sw_power_cap></{reasons}>
    <processes>{processes}</processes></gpu></nvidia_smi_log>'''


@pytest.mark.parametrize('name', ['clocks_event_reasons', 'clocks_throttle_reasons'])
def test_mapping_and_process_exclusions(monkeypatch, name):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3,1')
    devices, commands = [], []
    monkeypatch.setattr(gs.torch.cuda, 'get_device_properties', lambda d: (devices.append(d), SimpleNamespace(uuid='selected'))[1])
    monkeypatch.setattr(gs.os, 'getpid', lambda: 10)
    processes = ''.join(f'<process_info><pid>{pid}</pid><type>{kind}</type></process_info>'
                        for pid, kind in [(10,'C'),(20,'C'),(30,'C+G'),(40,'G')])
    monkeypatch.setattr(gs.subprocess, 'check_output', lambda cmd, **kw: (commands.append(cmd), xml(name, processes))[1])
    state = gs.snapshot('cuda:1', exclude_pids=(20,))
    assert devices == ['cuda:1'] and commands[0][-1] == 'GPU-selected'
    assert state['other_compute_processes'] == 1
    assert state['gpu_utilization_percent'] == 0
    assert state['memory_clock_mhz'] == 2600 and state['sm_clock_mhz'] == 1600
    assert state['clocks_throttle_reasons']['sw_power_cap'] == 'Not Active'
    assert 'selected' not in json.dumps(state)


@pytest.mark.parametrize('failure', [FileNotFoundError(), subprocess.TimeoutExpired(['GPU-secret'],5), ValueError()])
def test_unavailable_is_null_and_refused(monkeypatch, failure):
    def fail(*a, **kw): raise failure
    monkeypatch.setattr(gs.torch.cuda, 'get_device_properties', lambda d: SimpleNamespace(uuid='secret'))
    monkeypatch.setattr(gs.subprocess, 'check_output', fail)
    state = gs.snapshot()
    assert state['other_compute_processes'] is None
    assert state['sm_clock_mhz'] is None
    assert gs.rejection_reasons(state)
    assert 'secret' not in json.dumps(state)
    assert gs.snapshot('cpu')['status'] == 'not_measured'


@pytest.mark.parametrize('field,value,refused', [('pstate','P2',True), ('sm_clock_mhz',1599,True),
    ('sm_clock_mhz',1600,False), ('max_sm_clock_mhz',None,True), ('other_compute_processes',1,True),
    ('other_compute_processes',None,True)])
def test_loaded_thresholds(field, value, refused):
    state = dict(status='ok', pstate='P0', sm_clock_mhz=1600, max_sm_clock_mhz=2000, other_compute_processes=0)
    state[field] = value
    assert bool(gs.rejection_reasons(state)) == refused


def test_preflight_samples_during_load_and_refuses_busy_before_load(monkeypatch):
    active = []
    @contextmanager
    def load(device):
        active.append(True)
        yield
        active.pop()
    def sample(device):
        return dict(status='ok', other_compute_processes=0, pstate='P0',
                    sm_clock_mhz=1800 if active else 300, max_sm_clock_mhz=2000)
    monkeypatch.setattr(gs, 'snapshot', sample)
    monkeypatch.setattr(gs, 'sustained_load', load)
    assert len(gs.preflight()['under_load']) == 3
    monkeypatch.setattr(gs, 'snapshot', lambda d: sample(d) | dict(other_compute_processes=1))
    with pytest.raises(RuntimeError, match='other compute processes: 1'): gs.preflight()
    assert not active


def test_active_gpu_with_invisible_processes_is_refused(monkeypatch):
    monkeypatch.setattr(gs.torch.cuda,'get_device_properties',lambda d:SimpleNamespace(uuid='selected'))
    monkeypatch.setattr(gs.subprocess,'check_output',lambda *a,**kw:xml().replace('0 %','100 %'))
    state=gs.snapshot()
    assert state['other_compute_processes']==0 and state['gpu_utilization_percent']==100
    assert not gs.rejection_reasons(state,loaded=True)
    monkeypatch.setattr(gs,'sustained_load',lambda d:pytest.fail('Must reject before launching load'))
    with pytest.raises(RuntimeError,match='already active'):
        gs.preflight()
