import torch


def run(A, qweight, s2_zeros, s2_scales, s1_scales, ascales):
    """M token rows, N output channels, K input channels.

    Groups=K//128, Kbytes=K//2. Packed byte address [b,c,w,y,x,v,t]
    encodes n=32*b+16*u+8*v+w and k=32*c+16*x+4*y+t.
    u selects low/high nibble. Metadata [k//128,32*b+4*w+2*u+v]
    contains byte scale and low byte of -zero*scale. W8 is signed.
    """
    m, k = A.shape
    n = qweight.shape[0]
    if not (1 <= m <= 4096 and 64 <= n <= 32768 and 256 <= k <= 32768
            and n % 64 == 0 and k % 128 == 0):
        raise ValueError("shape outside the proposed task domain")
    activations = A.double()
    y = torch.empty((m, n), dtype=torch.float16, device=A.device)
    for begin in range(0, n, 64):
        end = begin + 64
        packed = qweight[begin:end].to(torch.int16)
        pair = torch.stack((packed & 15, (packed >> 4) & 15), dim=-1)
        tiled = pair.reshape(2, k // 32, 8, 4, 2, 2, 4, 2)
        codes = tiled.permute(0, 7, 5, 2, 1, 4, 3, 6).reshape(64, k // 128, 128)

        def metadata(t):
            physical = t[:, begin:end].reshape(k // 128, 2, 8, 4)
            return physical.transpose(2, 3).reshape(k // 128, 64).T.to(torch.int32)

        scale = metadata(s2_scales) & 255
        offset = metadata(s2_zeros)
        raw = codes * scale.unsqueeze(-1) + offset.unsqueeze(-1)
        weight = ((raw + 128) % 256 - 128).reshape(64, k)
        dot = (activations @ weight.double().T).float()
        gain = ascales.float()[:, None] * s1_scales[begin:end].float()[None, :]
        y[:, begin:end] = (dot * gain).half()
    return y
