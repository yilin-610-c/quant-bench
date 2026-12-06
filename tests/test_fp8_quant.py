import json
from pathlib import Path
import ml_dtypes
import numpy as np
import pytest
import torch
from qkbench.harness.evaluate import evaluate, run_case
from qkbench.harness.sandbox import Session
from qkbench.harness.timing import Timer
from qkbench.harness.worker import snapshot, output_escaped
from qkbench.tasks.fp8_quant import oracle, reference
from qkbench.tasks.fp8_quant.fixtures import witnesses
from qkbench.tasks.fp8_quant.spec import static_spec
from qkbench.tasks.fp8_quant.task import FP8QuantTask, from_inputs

SMOKE = Path(__file__).resolve().parents[1]/'src/qkbench/baselines/fp8_quant/numpy_smoke.py'
TASK = FP8QuantTask()


@pytest.fixture
def case():
    return from_inputs('witnesses', [{'X': witnesses()}])


@pytest.mark.parametrize('split', ['dev', 'hidden'])
def test_reference_oracle_all_cases(split):
    cases = TASK.cases(split, 713)
    for c in cases:
        for values, expected in zip(c.inputs, c.expected, strict=True):
            assert TASK.check(reference.quantize(values['X']), expected, c)['passed']
    x = cases[0].expected[0]
    assert x['codes'][0, 1:7].tolist() == [0x38, 0x3a, 0xb8, 0xba, 0, 0x80]
    assert x['scales'][0].tolist() == [1, 1, 2]
    assert x['codes'][2, :6].tolist() == [0, 0x80, 0x48, 0xc8, 0, 1]
    assert np.all(x['scales'][1:4] == np.float32(2**-22))
    assert x['codes'][4, :4].tolist() == [0x78, 0, 0x80, 0x80]


def test_all_finite_bf16_and_midpoints():
    bits = np.arange(65536, dtype=np.uint32)
    x = ((bits[(bits & 0x7f80) != 0x7f80]) << 16).view(np.float32)[:, None]
    a, b = reference.quantize(x), oracle.quantize(x)
    assert x.size == 65280 and all(a[k].tobytes() == b[k].tobytes() for k in a)
    mid = ((oracle.TABLE[:-1]+oracle.TABLE[1:])/2).astype(np.float32)
    mid = np.concatenate([mid, -mid])
    probes = np.concatenate([np.nextafter(mid, -np.inf), mid, np.nextafter(mid, np.inf)])
    assert probes.size == 756
    np.testing.assert_array_equal(oracle.encode(probes), probes.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))


def test_all_legal_scaled_bf16_pairs():
    bits = np.arange(65536, dtype=np.uint32)
    x = (bits[(bits & 0x7f80) != 0x7f80] << 16).view(np.float32)
    count = 0
    for k in range(-22, 121):
        scale = np.float32(2.**k)
        values = x[np.abs(x.astype(np.float64)) <= 448*float(scale)]
        q = np.divide(values, scale, dtype=np.float32)
        np.testing.assert_array_equal(oracle.encode(values.astype(np.float64)/float(scale)),
                                      q.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
        count += values.size
    assert count == 6763420


@pytest.mark.parametrize('fault', ['not_dict', 'missing', 'extra', 'shape', 'dtype'])
def test_checker_structure(case, fault):
    out = dict(case.expected[0])
    if fault == 'not_dict': out = out['codes']
    elif fault == 'missing': del out['codes']
    elif fault == 'extra': out['extra'] = np.ones(1)
    elif fault == 'shape': out['codes'] = out['codes'].ravel()
    else: out['codes'] = out['codes'].astype(np.int16)
    r = TASK.check(out, case.expected[0], case)
    assert r['failure_category'] == 'wrong_shape_dtype' and r['error_locations']['outputs']
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize('mutation', ['rule_a', 'ties_up', 'ties_down', 'zero_scale_one', 'tiny_zero', 'erase_negative_zero'])
def test_six_mutations_rejected(case, mutation):
    out = {k: v.copy() for k, v in case.expected[0].items()}
    if mutation == 'rule_a':
        x = case.inputs[0]['X'][0, :128]
        out['scales'][0, 0] = 2**(np.ceil(np.log2(np.max(np.abs(x))))-8)
        out['codes'][0, :128] = (x/out['scales'][0, 0]).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    elif mutation.startswith('ties_'):
        x = case.inputs[0]['X'][0, 1:5]
        low = np.searchsorted(oracle.TABLE, np.abs(x))-1
        out['codes'][0, 1:5] = (low+(mutation == 'ties_up')) | (np.signbit(x).astype(np.uint8) << 7)
    elif mutation == 'zero_scale_one':
        out['scales'][1] = 1
    elif mutation == 'tiny_zero':
        out['codes'][2] = 0
    else:
        out['codes'][out['codes'] == 128] = 0
    result = TASK.check(out, case.expected[0], case)
    assert not result['passed'] and result['failure_category'] == 'numerical_mismatch'


@pytest.mark.parametrize('fields', [('codes',), ('scales',), ('codes', 'scales')])
@pytest.mark.parametrize('nonfinite', [False, True])
def test_field_details_and_priority(case, fields, nonfinite):
    out = {k: v.copy() for k, v in case.expected[0].items()}
    for name in fields:
        if nonfinite:
            out[name][0, 0] = 255 if name == 'codes' else np.nan
        else:
            out[name].view(np.uint8 if name == 'codes' else np.uint32)[0, 0] ^= 1
    r = TASK.check(out, case.expected[0], case)
    assert r['failure_category'] == ('nonfinite' if nonfinite else 'numerical_mismatch')
    assert r['max_ulps'] is None and r['max_absolute_error'] is None
    assert set(r['error_locations']['outputs']) == set(fields)
    assert all(d['count'] == 1 and d['first']['index'] == [0, 0] for d in r['error_locations']['outputs'].values())
    json.dumps(r, allow_nan=False)
    out['scales'] = np.zeros(1, np.float64)
    assert TASK.check(out, case.expected[0], case)['failure_category'] == 'wrong_shape_dtype'


@pytest.mark.parametrize('body,category', [
    ('good_run(ctx, inputs, out)', None),
    ('good_run(ctx, inputs, out); return {"ignored": None}', None),
    ('return {"codes": torch.zeros_like(out["codes"])}', 'nonfinite'),
    ('out["scales"].fill_(1)', 'nonfinite'),
    ('out["codes"].zero_()', 'nonfinite'),
    ('out["codes"].fill_(127); out["scales"].fill_(1)', 'nonfinite'),
    ('good_run(ctx, inputs, out); out["codes"][0, 0] = 0', 'numerical_mismatch'),
    ('good_run(ctx, inputs, out); out["scales"][0, 0] = 2', 'numerical_mismatch'),
    ('out["codes"] = out["codes"].clone()', 'wrong_shape_dtype'),
    ('del out["scales"]', 'wrong_shape_dtype'),
    ('out["extra"] = None', 'wrong_shape_dtype'),
    ('out["codes"].resize_(1)', 'wrong_shape_dtype'),
    ('out["scales"].data = out["scales"].double()', 'wrong_shape_dtype'),
    ('good_run(ctx, inputs, out); inputs["X"].view(torch.int16)[0, 0] += 1', 'input_mutation'),
])
@pytest.mark.parametrize('batch', [False, True])
def test_subprocess_abi_faults(tmp_path, case, body, category, batch):
    path = tmp_path/'candidate.py'
    path.write_text(SMOKE.read_text().replace('def run(', 'def good_run(')
                    + f'\ndef run(ctx, inputs, out):\n    {body}\n')
    case.inputs *= 3; case.expected *= 3
    with Session(path) as session:
        result = run_case(session, TASK, case, measure=batch, warmup=0)
    assert result['failure_category'] == category, result
    assert result['passed'] == (category is None)
    assert result['failure_source'] == ('candidate' if category else None)


def test_roundtrip_reuse_and_legacy_reset(tmp_path, case):
    path = tmp_path/'candidate.py'
    path.write_text(SMOKE.read_text().replace('def run(', 'def good_run(') +
                    '\ndef run(ctx, inputs, out):\n    if isinstance(out, dict): good_run(ctx, inputs, out)\n'
                    '    else:\n        assert inputs["X"].dtype == torch.float32\n        out.fill_(1)\n')
    x = case.inputs[0]['X']
    sequence = from_inputs('reuse', [{'X': x}, {'X': -x}, {'X': x.copy()}])
    with Session(path) as session:
        assert session.prepare({}, case.static_spec)['ok']
        pointers = []
        for values, expected in zip(sequence.inputs, sequence.expected):
            r, out = session.call(values)
            assert r['ok'] and TASK.check(out, expected, case)['passed']
            pointers.append(r['input_identities'])
        assert pointers[0] == pointers[1] == pointers[2]
        assert not (session.directory/'output.npy').exists()
        with np.load(session.directory/'outputs.npz') as arrays:
            assert set(arrays.files) == {'codes', 'scales'}
        r, out = session.batch(sequence.inputs, warmup=0)
        assert r['ok'] and len(out) == 3
        assert all(c['stream_escape_outputs'] == {'codes': False, 'scales': False} for c in r['checks'])
        assert all(TASK.check(a, b, case)['passed'] for a, b in zip(out, sequence.expected))
        with np.load(session.directory/'outputs.npz') as arrays:
            assert set(arrays.files) == {f'{i}/{k}' for i in range(3) for k in ('codes', 'scales')}
        assert session.prepare({}, {'output_shape': [1, 1], 'output_dtype': 'float32'})['ok']
        assert session.call({'X': x})[1].tolist() == [[1]]
        assert (session.directory/'output.npy').exists()
        assert not (session.directory/'outputs.npz').exists()
        assert session.batch([{'X': x}])[1][0].tolist() == [[1]]
        with np.load(session.directory/'outputs.npz') as arrays:
            assert arrays.files == ['0']
        assert session.prepare({}, case.static_spec)['ok']
        r, out = session.call({'X': x})
        assert r['ok'] and TASK.check(out, case.expected[0], case)['passed']


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf, 1.00001])
def test_invalid_payload_rejected_before_transport(value):
    x = np.array([[value]], np.float32)
    for operation in (reference.quantize, oracle.quantize, static_spec):
        with pytest.raises(ValueError): operation(x)
    s = Session(SMOKE); s.input_dtypes = {'X': 'bfloat16'}
    with pytest.raises(ValueError): s.call({'X': x})
    with pytest.raises(ValueError): s.batch([{'X': x}])


def test_bf16_snapshot_bits():
    values = [torch.tensor([v], dtype=torch.int16).view(torch.bfloat16) for v in (0, -32768, 1)]
    assert len({snapshot({'X': x})['X'] for x in values}) == 3
    assert snapshot({'X': values[0]}) != snapshot({'X': values[0].view(torch.uint16)})


@pytest.mark.parametrize('shape,dtype', [((0, 1), np.float32), ((1, 0), np.float32), ((1,), np.float32), ((1, 1), np.float64)])
def test_input_shape_dtype(shape, dtype):
    with pytest.raises(ValueError): static_spec(np.zeros(shape, dtype))


@pytest.mark.parametrize('split', ['dev', 'hidden'])
def test_registered_cpu_smoke(tmp_path, split):
    r = evaluate('fp8_quant', SMOKE, split, 'cpu', measure=False, output_dir=tmp_path)
    assert r['summary']['passed'] and r['summary']['cases'] == (30 if split == 'dev' else 32)
    assert r['environment']['versions']['ml_dtypes'] == '0.5.4'
    assert not r['workloads'] and all('outputs' in c for c in r['cases'])
    assert json.loads(Path(r['result_path']).read_text())['summary'] == r['summary']


def test_per_field_stream_escape():
    for dtype, sentinel in ((np.uint8, 255), (np.float32, np.nan)):
        early = np.array([sentinel], dtype)
        assert output_escaped(early, early.copy())
        early[:] = 0
        assert not output_escaped(early, early.copy())
        assert output_escaped(early, np.ones(1, dtype))
    assert output_escaped(np.array([0.], np.float32), np.array([-0.], np.float32))


def test_batch_capture_follows_stop_before_sync(monkeypatch):
    actions = []
    class Event:
        def record(self): actions.append('event')
        def elapsed_time(self, other): return 1
    class Capture:
        def __init__(self, out): self.shape, self.dtype = out.shape, out.dtype
        def copy_(self, out, **kw): actions.append('capture')
    monkeypatch.setattr(torch.cuda, 'Event', lambda **kw: Event())
    monkeypatch.setattr(torch, 'empty_like', lambda out, **kw: Capture(out))
    timer = Timer('cpu'); timer.cuda = True
    timer.sync = lambda: actions.append('sync')
    out = {'codes': torch.zeros(1, dtype=torch.uint8), 'scales': torch.zeros(1)}
    timer.batch(lambda *args: actions.append('run'), [{}], [out], warmup=0)
    assert actions == ['event']*4 + ['sync', 'event', 'run', 'event', 'capture', 'capture', 'sync', 'sync']


def test_performance_bypass_rejected(case, tmp_path):
    for kwargs in ({'device': 'cuda'}, {'device': 'cpu', 'perf_reference_only': True}):
        with pytest.raises(ValueError): evaluate(TASK, SMOKE, output_dir=tmp_path, **kwargs)
    with pytest.raises(ValueError): run_case(None, TASK, case, measure=True, perf_reference_only=True)
    case.performance = {'fast_max_ulps': 4}
    with pytest.raises(ValueError): run_case(None, TASK, case, measure=True)
    with pytest.raises(ValueError): TASK.check(case.expected[0], case.expected[0], case)
