"""One decode step. Only Cache is updated. Index physical pages through PageIds."""
import math
import torch


def binary16(x):
    # CPU reference: avoid an unintended FP32 rounding at a binary16 midpoint.
    return torch.from_numpy(x.detach().cpu().numpy().astype("float16")).to(x.device)


def rotate(x, pos):
    power = torch.arange(64, dtype=torch.float64, device=x.device) / 64
    angle = pos * torch.pow(500000., -power)
    a, b = x.double().chunk(2, -1)
    return binary16(torch.cat((a*angle.cos() - b*angle.sin(), b*angle.cos() + a*angle.sin()), -1))


def read(pages, length):
    data = pages[:, :32768].reshape(-1, 8, 64, 64).to(torch.int16)
    codes = torch.stack((data & 15, (data >> 4) & 15), -1).flatten(-2)
    meta = pages[:, 32768:].view(torch.float16).reshape(-1, 2, 8, 64, 1)
    scale, zero = meta.unbind(1)
    values = (codes * scale.float() + (-scale * zero).half().float()).half()
    return values.permute(1, 0, 2, 3).flatten(1, 2)[:, :length]


def append(page, t, x):
    low, high = torch.aminmax(x.float(), dim=-1)
    scale = ((high - low) / 15).half()
    zero = (-15 * low / (high - low)).half()
    q = torch.round(x.float() * scale.float().reciprocal()[:, None] + zero[:, None])
    q = q.clamp(0, 15).to(torch.int16)
    page[:32768].view(8, 64, 64)[:, t] = (q[:, ::2] | (q[:, 1::2] << 4)).to(torch.int8)
    page[32768:].view(torch.float16).view(2, 8, 64)[:, :, t] = torch.stack((scale, zero))


def run(QKV, PageIds, History, Cache):
    output = []
    for x, page_ids, length in zip(QKV, PageIds, History):
        n = int(length)
        q, k, v = x.reshape(48, 128).split((32, 8, 8))
        q, k = rotate(q, n), rotate(k, n)
        full = []
        for ids, current in zip(page_ids, (k, v)):
            past = read(Cache[ids.long()], n)
            full.append(torch.cat((past, current[:, None]), 1).repeat_interleave(4, 0).double())
            append(Cache[int(ids[n // 64])], n % 64, current)
        logits = (q.double()[:, None] * full[0]).sum(-1) / math.sqrt(128.)
        weights = torch.exp(logits - logits.amax(-1, keepdim=True))
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-6)
        output.append(binary16((weights[..., None] * full[1]).sum(1)))
    return torch.stack(output)
