"""Controlled candidates, equivalent recipe, and explicit faulty variants."""
import numpy as np
from . import reference
from .spec import GROUP


class Direct:
    backend = "numpy"

    def __init__(self, device="cpu"):
        if device != "cpu":
            raise ValueError("NumPy candidate supports CPU only")

    def prepare(self, w, static_spec):
        return {"r": reference.reconstruct(w), "sW": w.sW.copy()}

    def run(self, ctx, task, inputs, y):
        a, s = ((inputs["A"], inputs["sA"]) if task == "C1"
                else reference.quantize(inputs["X"]))
        y[:] = reference.exact_epilogue(reference.safe_integer_dot(a, ctx["r"]), s, ctx["sW"])

    def release(self, ctx):
        if ctx is not None:
            ctx.clear()


class Factorized(Direct):
    def prepare(self, w, static_spec):
        return {"q": reference.unpack(w), "b": w.b.astype(np.int64),
                "z": w.z.astype(np.int64), "sW": w.sW.copy()}

    def run(self, ctx, task, inputs, y):
        a, s = ((inputs["A"], inputs["sA"]) if task == "C1"
                else reference.quantize(inputs["X"]))
        # Object integers also keep factorized intermediate products exact.
        dot = np.zeros((a.shape[0], ctx["q"].shape[0]), dtype=object)
        for h in range(ctx["b"].shape[1]):
            aa = a[:, h * GROUP:(h + 1) * GROUP].astype(object)
            qq = ctx["q"][:, h * GROUP:(h + 1) * GROUP].astype(object)
            dot += (aa @ qq.T - aa.sum(axis=1)[:, None] * ctx["z"][:, h]) * ctx["b"][:, h]
        y[:] = reference.exact_epilogue(dot, s, ctx["sW"])


class WrongGroup(Direct):
    def prepare(self, w, static_spec):
        return {"r": w.b[:, :1].astype(np.int64) *
                (reference.unpack(w) - w.z[:, :1].astype(np.int64)), "sW": w.sW.copy()}


class MissingZero(Direct):
    def prepare(self, w, static_spec):
        return {"r": w.b[:, np.arange(w.k) // GROUP].astype(np.int64) * reference.unpack(w),
                "sW": w.sW.copy()}


class SwappedNibbles(Direct):
    def prepare(self, w, static_spec):
        q = reference.unpack(w).reshape(w.n, -1, 2)[:, :, ::-1].reshape(w.n, w.k)
        g = np.arange(w.k) // GROUP
        return {"r": w.b[:, g].astype(np.int64) * (q - w.z[:, g].astype(np.int64)),
                "sW": w.sW.copy()}


class BypassA8(Direct):
    def run(self, ctx, task, inputs, y):
        if task == "C2":
            y[:] = (inputs["X"].astype(np.float64) @ ctx["r"].T * ctx["sW"]).astype(np.float32)
        else:
            super().run(ctx, task, inputs, y)


class StaleActivation(Direct):
    def run(self, ctx, task, inputs, y):
        if "cached_y" not in ctx:
            super().run(ctx, task, inputs, y)
            ctx["cached_y"] = y.copy()
        else:
            y[:] = ctx["cached_y"]


class MutateInput(Direct):
    def run(self, ctx, task, inputs, y):
        super().run(ctx, task, inputs, y)
        a = inputs["A"] if task == "C1" else inputs["X"]
        a.flat[-1] = 1 if a.flat[-1] == 0 else 0


class PrepareError(Direct):
    def prepare(self, w, static_spec):
        raise RuntimeError("controlled prepare failure")


class RunError(Direct):
    def run(self, ctx, task, inputs, y):
        raise RuntimeError("controlled run failure")


class PrepareMutation(Direct):
    def prepare(self, w, static_spec):
        ctx = super().prepare(w, static_spec)
        w.qW.flat[0] ^= np.uint8(1)
        return ctx


class Sleep(Direct):
    def run(self, ctx, task, inputs, y):
        import time
        time.sleep(5)


REGISTRY = {"direct": Direct, "factorized": Factorized,
            "wrong_group": WrongGroup, "missing_zero": MissingZero,
            "swapped_nibbles": SwappedNibbles, "bypass_a8": BypassA8,
            "stale_activation": StaleActivation, "mutate_input": MutateInput,
            "prepare_error": PrepareError, "run_error": RunError,
            "prepare_mutation": PrepareMutation, "sleep": Sleep}


def load_candidate(name, device):
    if name == "triton_w4":
        from .triton_w4_candidate import TritonW4
        return TritonW4(device)
    if name in ('int8_online','int8_expanded'):
        from .int8_candidate import OnlineInt8,ExpandedInt8
        return (OnlineInt8 if name=='int8_online' else ExpandedInt8)(device)
    if name == "torch":
        from .torch_candidate import TorchCandidate
        return TorchCandidate(device)
    if name in REGISTRY:
        return REGISTRY[name](device)
    # Minimal external candidate entrypoint; no task DSL or agent protocol.
    if ":" in name:
        import importlib
        module, symbol = name.split(":", 1)
        return getattr(importlib.import_module(module), symbol)(device=device)
    raise ValueError(f"unknown candidate {name}")
