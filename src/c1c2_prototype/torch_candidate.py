"""Multi-operation CPU/CUDA integration candidate, not an optimized baseline."""
import torch


class TorchCandidate:
    backend = "torch"
    event_stream_joined = True  # all operations use the caller's current stream

    def __init__(self, device="cpu"):
        self.device = device
        torch.set_num_threads(1)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; no GPU correctness has been verified")

    def prepare(self, w, static_spec):
        # Canonical tensors are staged by the caller before this boundary.
        n, packed = w.qW.shape
        k = packed * 2
        if k * 16256 > 2**53:
            raise ValueError("FP64 exact-integer reduction bound exceeded (backend limitation)")
        q = torch.empty((n, k), dtype=torch.int64, device=self.device)
        q[:, 0::2] = w.qW.to(torch.int64) & 15
        q[:, 1::2] = w.qW.to(torch.int64) >> 4
        groups = torch.arange(k, device=self.device) // 128
        r = w.b[:, groups].to(torch.int64) * (q - w.z[:, groups].to(torch.int64))
        return {"r": r.to(torch.float64), "sW": w.sW.to(torch.float64)}

    def run(self, ctx, task, inputs, y):
        if task == "C2":
            x = inputs["X"].to(torch.float32)
            maximum = x.abs().amax(dim=1)
            scale = torch.where(maximum == 0, torch.ones_like(maximum), maximum / 127)
            a = torch.round(x / scale[:, None]).clamp(-127, 127).to(torch.int8)
        else:
            a, scale = inputs["A"], inputs["sA"]
        dot = a.to(torch.float64) @ ctx["r"].T
        # FP64 epilogue is a candidate arithmetic choice, not the exact oracle.
        y.copy_((dot * scale.to(torch.float64)[:, None] * ctx["sW"][None, :]).to(torch.float32))

    def release(self, ctx):
        if ctx is not None:
            ctx.clear()
