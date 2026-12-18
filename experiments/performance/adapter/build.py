"""Create the GPU page-table adapter from the archived OmniServe 02b2925 solution."""
import argparse
import json
from pathlib import Path

from qkbench.bench.kv4_baseline import adapt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = adapt(json.loads(args.original.read_text()))
    with args.output.open("x") as stream:
        json.dump(result, stream)
