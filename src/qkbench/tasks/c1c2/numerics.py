"""CPU-only characterization of saved H100 values, not a quantizer policy change."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import reference, oracle
from qkbench.harness.check import compare_output, ulp_distance
from .spec import ROOT, Weight, digest_bytes

SOURCE = "https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu#L32-L48"


def load_case(path):
    data = json.loads(Path(path).read_text())
    x = np.array(data["x_fp16_bits"], np.uint16).view(np.float16)[None, :]
    w = Weight(np.frombuffer(bytes.fromhex(data["qW_hex"]), np.uint8).copy().reshape(data["N"], data["K"]//2),
               np.array(data["b"], np.uint8), np.array(data["z"], np.uint8),
               np.array(data["sW_fp32_bits"], np.uint32).view(np.float32))
    target = np.array(data["oracle_y_fp32_bits"], np.uint32).view(np.float32)[None, :]
    observed = np.array(data["observed_gpu_y_fp32_bits"], np.uint32).view(np.float32)[None, :]
    return data, w, x, target, observed


def characterize(path):
    data, w, x, saved_target, observed = load_case(path)
    target = reference.evaluate("C2", w, {"X": x})
    independent = oracle.evaluate("C2", w, {"X": x})
    np.testing.assert_array_equal(target, independent)
    np.testing.assert_array_equal(target.view(np.uint32), saved_target.view(np.uint32))
    codes, scale = reference.quantize(x)
    maximum = np.abs(x.astype(np.float32)).max(axis=1)
    alt_scale = maximum * np.float32(1/127)
    alt_scale[maximum == 0] = 1
    alt_codes = np.clip(np.rint(np.divide(x.astype(np.float32), alt_scale[:, None], dtype=np.float32)), -127, 127).astype(np.int8)
    dot = reference.safe_integer_dot(alt_codes, reference.reconstruct(w))
    prediction = (dot.astype(np.float64)*alt_scale.astype(np.float64)[:, None]*w.sW.astype(np.float64)[None, :]).astype(np.float32)
    differences = []
    for _, n in np.argwhere(target != observed):
        differences.append({"original_row": 2, "channel": int(n),
            "target_bits": f"0x{int(target.view(np.uint32)[0,n]):08x}",
            "observed_bits": f"0x{int(observed.view(np.uint32)[0,n]):08x}",
            "target": float(target[0,n]), "observed": float(observed[0,n]),
            "ulps": int(ulp_distance(target, observed)[0,n]),
            "absolute_error": float(abs(float(target[0,n])-float(observed[0,n])))})
    return {"mode": "CPU-only analysis of historical GPU output", "fixture_sha256": digest_bytes(Path(path).read_bytes()),
        "original_fixture_sha256": data["original_fixture_sha256"], "original_output_sha256": data["original_output_sha256"],
        "gate": compare_output(observed, target), "amax": float(maximum[0]),
        "scale_reference_bits": f"0x{int(scale.view(np.uint32)[0]):08x}",
        "scale_reciprocal_bits": f"0x{int(alt_scale.view(np.uint32)[0]):08x}",
        "codes_unchanged": bool(np.array_equal(codes, alt_codes)),
        "reciprocal_prediction_matches_all_8_observed_outputs": bool(np.array_equal(prediction.view(np.uint32), observed.view(np.uint32))),
        "differences": differences, "source": SOURCE,
        "inference_boundary": "Saved outputs are exactly consistent with the source-documented reciprocal optimization; actual GPU scale was not directly captured. No new GPU execution."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=ROOT/"tests/fixtures/h100_c2_row2.json")
    parser.add_argument("--output", type=Path)
    args=parser.parse_args()
    report=characterize(args.fixture)
    text=json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
