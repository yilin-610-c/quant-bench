"""Readable CPU demonstration, using physical byte coordinates and INT64 accumulation."""
import torch


def run(A,qweight,s2_zeros,s2_scales,s1_scales,ascales,Y):
    n,k=qweight.shape[0],A.shape[1]
    cols=torch.arange(k,device=A.device)
    for row in range(n):
        tile,r=divmod(row,32)
        hi,r=divmod(r,16)
        v,lane=divmod(r,8)
        addr=(tile*(k//32)+cols//32)*512+64*lane+16*(cols%16//4)+8*(cols%32//16)+4*v+cols%4
        q=(qweight.flatten()[addr].long()>>(4*hi))&15
        idx=tile*32+lane*4+hi*2+v
        w=(q*(s2_scales[cols//128,idx].long()&255)+s2_zeros[cols//128,idx]).to(torch.int8)
        dot=(A.long()*w.long()).sum(dim=1)
        Y[:,row]=(dot.float()*(ascales.float()*s1_scales[row].float())).half()
