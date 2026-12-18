import torch


def run(X,codes,scales):
    gate,up=X.chunk(2,dim=1)
    middle=((gate.float()/(1+(-gate.float()).exp())).half()*up).float()
    amax=middle.abs().max(dim=1).values
    codes.copy_((middle*(torch.full_like(amax,127)/amax)[:,None]).round().clamp(-128,127))
    scales.copy_(amax/127)
