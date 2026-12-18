import torch


def get_inputs(axes_and_scalars, device):
    m, n, k = (axes_and_scalars[a] for a in ("M", "N", "K"))
    # 每个物理字节生成两个独立 U4。两项组元数据共用同一物理列次序。
    scales = torch.randint(1, 9, (k // 128, n), device=device, dtype=torch.int8)
    zp = torch.randint(0, 16, scales.shape, device=device, dtype=torch.int8)
    return {
        "A": torch.randint(-127, 128, (m, k), device=device, dtype=torch.int8),
        "qweight": torch.randint(-128, 128, (n, k // 2), device=device, dtype=torch.int8),
        "s2_zeros": -zp * scales,
        "s2_scales": scales,
        "s1_scales": (0.001 + 0.009 * torch.rand(n, device=device)).half(),
        "ascales": (0.001 + 0.009 * torch.rand(m, device=device)).half(),
    }


def run(A, qweight, s2_zeros, s2_scales, s1_scales, ascales):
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
        # 界内整数乘加在 binary64 中精确，避免依赖设备的整数矩阵乘支持。
        dot = (activations @ weight.double().T).float()
        gain = ascales.float()[:, None] * s1_scales[begin:end].float()[None, :]
        y[:, begin:end] = (dot * gain).half()
    return y
