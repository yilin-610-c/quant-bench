"""CPU-only, independent checks for the proposed FP8 task; no harness changes."""
import argparse
import importlib.util
import json
import platform
from pathlib import Path
import sys
import warnings

import ml_dtypes
import numpy as np
import torch

COMMIT = '09e7d8e7edfb12b84042526bff814844b2c1dbbf'
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / 'artifacts/fp8_rule_validation'


def positive_table():
    """Decode finite E4M3FN codes from sign/exponent/fraction, not a library cast."""
    codes = np.arange(127)
    exponent, fraction = codes >> 3, codes & 7
    return np.where(exponent == 0, fraction * 2.0**-9,
                    (1 + fraction / 8) * np.exp2(exponent - 7))


TABLE = positive_table()


def table_encode(values):
    """Independent nearest/ties-even/saturating oracle, preserving sign of zero."""
    x = np.asarray(values, dtype=np.float64)
    assert np.isfinite(x).all()
    a = np.minimum(np.abs(x), TABLE[-1])
    hi = np.minimum(np.searchsorted(TABLE, a, side='left'), 126)
    lo = np.maximum(hi - 1, 0)
    dl, dh = a - TABLE[lo], TABLE[hi] - a
    choose_hi = (dh < dl) | ((dh == dl) & ((hi & 1) == 0))
    code = np.where(choose_hi, hi, lo).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def cast_ml(values):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.asarray(values).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)


def cast_torch(values):
    return torch.from_numpy(np.asarray(values, dtype=np.float32).copy()).to(
        torch.float8_e4m3fn).view(torch.uint8).numpy()


def mismatch(a, b):
    return int(np.count_nonzero(np.asarray(a) != np.asarray(b)))


def scale_b_exact(amax):
    """Smallest power of two covering amax/448; exact dyadic thresholds, no log."""
    exponents = np.arange(-22, 121)
    thresholds = 448.0 * np.exp2(exponents)
    clamped = np.maximum(np.asarray(amax, dtype=np.float64), float(np.float32(1e-4)))
    idx = np.searchsorted(thresholds, clamped, side='left')
    return np.exp2(exponents[idx]).astype(np.float32)


def bf16_all():
    bits = np.arange(65536, dtype=np.uint16)
    finite = (bits & 0x7f80) != 0x7f80
    bits = bits[finite]
    return bits, (bits.astype(np.uint32) << 16).view(np.float32)


def source_cast(source, x):
    x = np.asarray(x, dtype=np.float32)
    tensor = torch.from_numpy(x.copy()).to(torch.bfloat16)
    q, s = source.per_token_cast_to_fp8(tensor, use_ue8m0=True, gran_k=128)
    return q.view(torch.uint8).numpy(), s.numpy()


def independent_group_quant(x):
    x = np.asarray(x, dtype=np.float32)
    m, k = x.shape
    q = np.empty((m, k), np.uint8)
    scales = np.empty((m, (k + 127) // 128), np.float32)
    for row in range(m):
        for group, start in enumerate(range(0, k, 128)):
            values = x[row, start:start+128]
            scale = scale_b_exact(np.max(np.abs(values)))
            scales[row, group] = scale
            # BF16 / power-of-two is exact in binary64 throughout this task's domain.
            q[row, start:start+128] = table_encode(values.astype(np.float64) / float(scale))
    return q, scales


def check_conversion():
    finite = np.concatenate([TABLE, -TABLE])
    expected_codes = np.concatenate([np.arange(127), np.arange(128, 255)]).astype(np.uint8)
    mid = ((TABLE[:-1] + TABLE[1:]) / 2).astype(np.float32)
    mid = np.concatenate([mid, -mid])
    probes = np.concatenate([np.nextafter(mid, -np.inf, dtype=np.float32), mid,
                             np.nextafter(mid, np.inf, dtype=np.float32)])
    expected = table_encode(probes)
    assert mismatch(cast_ml(finite), expected_codes) == 0
    assert mismatch(cast_ml(probes), expected) == 0
    assert mismatch(cast_torch(probes), expected) == 0
    extras = np.array([0., -0., 448., 449., 464., 465., 480., 1e9,
                       -465., np.inf, -np.inf, np.nan], dtype=np.float32)
    return dict(finite_code_roundtrips=len(finite), midpoint_count=len(mid),
                midpoint_and_neighbors=len(probes), ml_mismatches=0, torch_mismatches=0,
                overflow_probes=[dict(input=str(x), ml_code=f'0x{m:02x}',
                                     torch_code=f'0x{t:02x}')
                                 for x, m, t in zip(extras, cast_ml(extras), cast_torch(extras))])


def check_source_scales(source, bits, values):
    # Each row contains one real value and 127 padded zeros: every finite BF16 pattern.
    codes, scales = source_cast(source, values[:, None])
    expected_s = scale_b_exact(np.abs(values))[:, None]
    expected_q = table_encode(values.astype(np.float64)[:, None] / expected_s.astype(np.float64))
    assert mismatch(scales.view(np.uint32), expected_s.view(np.uint32)) == 0
    assert mismatch(codes, expected_q) == 0
    return dict(finite_bf16_patterns=len(bits), scale_mismatches=0, code_mismatches=0,
                min_scale=float(scales.min()), max_scale=float(scales.max()))


def check_all_scaled_values(values):
    counts = dict(valid_pairs=0, fp32_inexact_pairs=0, fp32_nonzero_subnormal_pairs=0,
                  fp32_underflow_to_zero_pairs=0, division_vs_multiplication_mismatches=0,
                  ml_vs_exact_mismatches=0, torch_vs_exact_mismatches=0,
                  simulated_ftz_vs_exact_mismatches=0)
    tiny = np.finfo(np.float32).tiny
    with np.errstate(under='ignore'):
        for exponent in range(-22, 121):
            s = np.float32(2.0**exponent)
            x = values[np.abs(values.astype(np.float64)) <= 448.0 * float(s)]
            exact = x.astype(np.float64) / float(s)
            divided = np.divide(x, s, dtype=np.float32)
            multiplied = np.multiply(x, np.float32(1.0 / float(s)), dtype=np.float32)
            expected = table_encode(exact)
            counts['valid_pairs'] += len(x)
            counts['fp32_inexact_pairs'] += mismatch(divided.astype(np.float64), exact)
            counts['fp32_nonzero_subnormal_pairs'] += int(np.count_nonzero((divided != 0) & (np.abs(divided) < tiny)))
            counts['fp32_underflow_to_zero_pairs'] += int(np.count_nonzero((divided == 0) & (exact != 0)))
            counts['division_vs_multiplication_mismatches'] += mismatch(divided.view(np.uint32), multiplied.view(np.uint32))
            counts['ml_vs_exact_mismatches'] += mismatch(cast_ml(divided), expected)
            counts['torch_vs_exact_mismatches'] += mismatch(cast_torch(divided), expected)
            # Emulate sign-preserving flush of FP32 subnormal inputs and outputs.
            input_ftz = np.where(np.abs(x) < tiny, np.copysign(np.float32(0), x), x)
            ftz = np.multiply(input_ftz, np.float32(1.0 / float(s)), dtype=np.float32)
            ftz = np.where(np.abs(ftz) < tiny, np.copysign(np.float32(0), ftz), ftz)
            counts['simulated_ftz_vs_exact_mismatches'] += mismatch(cast_ml(ftz), expected)
    for k in counts:
        if k.endswith('mismatches'):
            assert counts[k] == 0, (k, counts[k])
    return counts


def check_witnesses(source):
    witnesses = []
    for amax in (400., 448., 450.):
        x = np.zeros((1, 128), np.float32)
        x[0, :5] = [amax, 1.0625, 1.1875, -1.0625, -1.1875]
        codes, scales = source_cast(source, x)
        expected, expected_s = independent_group_quant(x)
        assert np.array_equal(codes, expected) and np.array_equal(scales, expected_s)
        s_a = 2.0**(np.ceil(np.log2(amax))-8)
        witnesses.append(dict(amax=amax, rule_a_scale=s_a, rule_b_scale=float(scales[0, 0]),
                              inputs=x[0, :5].tolist(), rule_b_codes=codes[0, :5].tolist(),
                              rule_a_codes=table_encode(x[0, :5] / s_a).tolist()))
    assert witnesses[0]['rule_a_codes'] != witnesses[0]['rule_b_codes']
    assert witnesses[1]['rule_a_codes'] != witnesses[1]['rule_b_codes']
    assert witnesses[2]['rule_a_codes'] == witnesses[2]['rule_b_codes']
    # Both even-down and even-up ties, positive and negative, at a fixed B scale of 1.
    x = np.zeros((1, 128), np.float32)
    x[0, :7] = [400, 1.0625, 1.1875, -1.0625, -1.1875, 2**-10, -2**-10]
    codes, scales = source_cast(source, x)
    assert codes[0, 1:7].tolist() == [0x38, 0x3a, 0xb8, 0xba, 0, 0x80]
    tiny_x = np.zeros((1, 128), np.float32)
    tiny_x[0, :6] = [0., -0., 2**-20, -2**-20, 2**-32, 2**-31]
    tiny_q, tiny_s = source_cast(source, tiny_x)
    assert tiny_q[0, :6].tolist() == [0, 0x80, 0x48, 0xc8, 0, 1]
    assert float(tiny_s[0, 0]) == 2**-22
    zeros = np.zeros((1, 128), np.float32)
    zeros[0, 1] = -0.
    zero_q, zero_s = source_cast(source, zeros)
    assert float(zero_s[0, 0]) == 2**-22 and zero_q[0, 1] == 0x80
    low = np.searchsorted(TABLE, [1.0625, 1.1875]) - 1
    high = low + 1
    # Reject both always-down and always-up tie policies, plus scale=1 for zero.
    mutant_rejections = dict(rule_a_at_400_and_448=2,
                             ties_always_lower=mismatch(low, codes[0, 1:3]),
                             ties_always_higher=mismatch(high, codes[0, 1:3]),
                             zero_scale_one=int(float(zero_s[0, 0]) != 1),
                             tiny_group_all_zero=int(np.any(tiny_q[0, 2:] != 0)),
                             negative_zero_erased=int(zero_q[0, 1] != 0))
    assert all(n > 0 for n in mutant_rejections.values())
    return dict(scale_witnesses=witnesses,
                ties=dict(inputs=x[0, 1:7].tolist(), codes=codes[0, 1:7].tolist()),
                tiny_group=dict(inputs=tiny_x[0, :6].tolist(), scale=float(tiny_s[0, 0]),
                                codes=tiny_q[0, :6].tolist()),
                zero_group=dict(scale=float(zero_s[0, 0]), codes=zero_q[0, :2].tolist()),
                mutant_rejections=mutant_rejections,
                rounded_449=float(np.float32(ml_dtypes.bfloat16(449))))


def check_shapes(source, values):
    rng = np.random.default_rng(20261205)
    shapes = [(1, 1), (3, 100), (2, 128), (3, 129), (3, 200), (3, 256),
              (2, 4096), (2, 8192)]
    checked = 0
    for shape in shapes:
        x = rng.choice(values, size=shape)
        actual_q, actual_s = source_cast(source, x)
        expected_q, expected_s = independent_group_quant(x)
        assert np.array_equal(actual_q, expected_q), shape
        assert np.array_equal(actual_s.view(np.uint32), expected_s.view(np.uint32)), shape
        checked += x.size
    # Different groups deliberately have different amax, plus a partial final group.
    x = np.zeros((2, 257), np.float32)
    x[:, 0] = 400; x[:, 128] = 450; x[:, 256] = 2**-20
    x[1, 1] = -0.
    q, s = source_cast(source, x)
    ref_q, ref_s = independent_group_quant(x)
    assert np.array_equal(q, ref_q) and np.array_equal(s.view(np.uint32), ref_s.view(np.uint32))
    return dict(random_shapes=shapes, random_elements=checked,
                group_boundary_shape=list(x.shape), group_boundary_scales=s.tolist(), mismatches=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ARTIFACTS/'deepgemm_math.py')
    parser.add_argument('--output', type=Path, default=ARTIFACTS/'results.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(False)
    np.seterr(under='ignore')
    spec = importlib.util.spec_from_file_location('pinned_deepgemm_math', args.source)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    bits, values = bf16_all()
    result = dict(environment=dict(python=sys.version.split()[0], platform=platform.platform(),
                                   numpy=np.__version__, ml_dtypes=ml_dtypes.__version__,
                                   torch=torch.__version__, device='cpu', flush_denormal=False),
                  deepgemm_commit=COMMIT,
                  source_url=f'https://github.com/deepseek-ai/DeepGEMM/blob/{COMMIT}/deep_gemm/utils/math.py')
    stages = [('conversion', lambda: check_conversion()),
              ('source_all_bf16', lambda: check_source_scales(source, bits, values)),
              ('scaled_domain', lambda: check_all_scaled_values(values)),
              ('witnesses', lambda: check_witnesses(source)),
              ('shapes', lambda: check_shapes(source, values))]
    for name, check in stages:
        result[name] = check()
        print(name, 'PASS', flush=True)
    result['status'] = 'passed'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
