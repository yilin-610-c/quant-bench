import torch

def run(X):
    gate, up = X.chunk(2, dim=-1)
    g = gate.float()
    silu = (g / (1.0 + torch.exp(-g))).half()
    middle = (silu * up).half().float()
    peak = middle.abs().amax(dim=1)
    scales = (peak / 127.0).half()
    if not X.isfinite().all() or not peak.isfinite().all() or not scales.isfinite().all() or (scales == 0).any():
        raise ValueError("outside initial workload domain")
    codes = torch.round(middle * torch.div(torch.full_like(peak, 127.0), peak)[:, None]).clamp(-128,127).to(torch.int8)
    return codes, scales
