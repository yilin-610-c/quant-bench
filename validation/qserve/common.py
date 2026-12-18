import ast
import ctypes
import json
from pathlib import Path
from typing import Any, List, Optional

import torch


def definitions(path):
    namespace = {}
    if path.suffix == ".py":
        exec(path.read_text(), namespace)
        return namespace["run"]
    spec = json.loads(path.read_text().split("```json\n")[1].split("\n```")[0])
    exec(spec["reference"], namespace)
    return namespace["run"]


def extract(root, filename, name, namespace, parent=None):
    tree = ast.parse((root / filename).read_text())
    nodes = tree.body if not parent else next(x for x in tree.body if getattr(x, "name", None) == parent).body
    node = next(x for x in nodes if getattr(x, "name", None) == name)
    if name == "W4A8OF16LinearDynamicInputScale":
        node.body[0].args.defaults[-1] = ast.Constant("cpu")
    exec(compile(ast.fix_missing_locations(ast.Module([node], [])), filename, "exec"), namespace)
    return namespace[name]


def upstream(root):
    ns = dict(torch=torch, Optional=Optional, Any=Any, List=List)
    linear = extract(root, "omniserve/modeling/layers/quantized_linear/w4a8_linear.py",
                     "W4A8OF16LinearDynamicInputScale", ns)
    for name in ("convert_pyslice_to_tensor", "load_tensor_parallel_weights"):
        extract(root, "omniserve/utils/weight_utils.py", name, ns)
    load = extract(root, "omniserve/modeling/models/llama_w4a8_unpad.py",
                   "load_weights", ns, parent="LlamaForCausalLM")
    return linear, load, ns


def scalar(lib, q, s, z):
    n, half_k = q.shape
    codes = torch.empty((n, 2 * half_k), dtype=torch.uint8)
    weights = torch.empty_like(codes, dtype=torch.int8)
    fn = ctypes.CDLL(str(lib.resolve())).decode
    fn.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 5
    fn.restype = None
    fn(n, half_k*2, *(x.data_ptr() for x in (q,s,z,codes,weights)))
    return codes, weights


def epilogue(dot, channel, token):
    return (dot.float() * (channel.float()[None, :] * token.float()[:, None])).half()
