"""Disjoint development, calibration and one-pass audit of the candidate policies."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

from common import definitions, epilogue, scalar, upstream

SPLITS = {"dev": 1701, "cal": 8209, "hold": 35423}
MS = [1,31,32,33,127,128,129]
FAMILIES = ["random"]*7 + ["cancel","midpoint","double_round","unsigned_scale","tiny","large"]


def fixture(i,seed):
    mode = FAMILIES[i]
    g = torch.Generator().manual_seed(seed+101*i)
    def rand(l,h,shape):
        return torch.randint(l,h,shape,generator=g)
    m = MS[i%7]
    n = 128 if i%2==0 else 192
    k = [256,384,512,4096,768,4224,1024][i%7] if mode=="random" else 256
    if mode in ("cancel","double_round"):
        k,n,m = 14336,64,3
    j = k//128
    # Guaranteed legal codes for every generated group, including offset wrap.
    s,z = rand(1,18,(n,j,1)),rand(0,16,(n,j,1))
    low = (z - 128//s).clamp_min(0)
    high = torch.minimum((z+127//s).clamp_max(15),255//s)
    q = low + (torch.rand(n,j,128,generator=g)*(high-low+1)).long()
    a = rand(-128,128,(m,k)).to(torch.int8)
    c = (0.002+torch.rand(n,generator=g)*0.08).half()
    t = (0.001+torch.rand(m,generator=g)*0.01).half()
    if mode=="tiny":
        c.fill_(2**-15); t.fill_(2**-16)
        a[0].zero_()
    if mode=="unsigned_scale":
        s.fill_(128); z.fill_(1); q = rand(0,2,q.shape)
    if mode=="cancel":
        s.fill_(127); z.zero_(); q.fill_(1)
        c.fill_(2**-8); t.fill_(2**-5)
        a.fill_(127); a[:,k//2:] = -127
        a[1,-1] += 1; a[2,-1] -= 1
    if mode=="midpoint":
        # D=4097/4098/4099 straddle the binary16 midpoint at 1+2^-11.
        s.fill_(1); z.zero_(); q.zero_(); a.fill_(1)
        # K=256 is too short for 4099 unit contributions. Use activation=2.
        a.fill_(2); a[:,0] = 1
        flat = q.view(n,k)
        flat[:,1:137] = 15
        flat[:,137] = 8
        flat[:,0] = 1 + (torch.arange(n)%3)
        c.fill_(2**-6); t.fill_(2**-6)
    if mode=="double_round":
        s.fill_(127); z.zero_(); q.zero_(); a.zero_()
        target = 2**24+8192
        count,rest = divmod(target,127*127)
        a[:,:count] = 127; q.view(n,k)[:,:count] = 1
        s[:,-1] = 1
        units, rem = divmod(rest,127)
        q[:,-1,:units+2] = 1; a[:,-128:-128+units] = 127
        a[:,-128+units] = rem
        a[:,-128+units+1] = torch.tensor([-1,0,1],dtype=torch.int8)
        c.fill_(2**-12); t.fill_(2**-12)
    if mode=="large":
        # Include the largest finite half, its negative, and an exactly zero scale.
        s.fill_(1); z.zero_(); q.zero_(); q.view(n,k)[:,0] = 1
        a[:,0] = 1; a[::2,0] = -1
        c.fill_(2047); t.fill_(32); t[0] = 0
    # Distinguish deterministic challenge families across splits, preserving
    # dot products and their boundary construction. Vary channel scales too.
    if mode in ("midpoint","double_round","cancel","large"):
        perm = torch.randperm(128,generator=g)
        a = a.reshape(m,j,128)[:,:,perm].reshape(m,k).contiguous()
        q = q[:,:,perm].contiguous()
        c[1::3] *= {"dev":0.5,"cal":0.25,"hold":0.125}[
            next(key for key,base in SPLITS.items() if base==seed)]
    return mode,q,z,s,a,c,t


def distance(x,y):
    # Fold signed zero and measure adjacent finite binary16 values.
    def order(v):
        bits = v.contiguous().view(torch.int16).int()
        return torch.where(bits<0,-32768-bits,bits)
    return (order(x)-order(y)).abs()


def interval_fail(x, real):
    # Midpoints bracket the RN-even bin. Including ties makes a conservative
    # interval test for a slightly perturbed real value. Extend max finite by
    # one virtual step to compute the finite/overflow rounding boundary.
    v = x.double()
    up = torch.nextafter(x,torch.full_like(x,float("inf"))).double()
    dn = torch.nextafter(x,torch.full_like(x,float("-inf"))).double()
    up = torch.where(up==float("inf"),65536.,up)
    dn = torch.where(dn==float("-inf"),-65536.,dn)
    bound = real.abs() * (4 * 2**-24)
    return (~x.isfinite()) | ((dn+v)*0.5>real+bound) | ((v+up)*0.5<real-bound)


def record(x,y):
    finite = torch.isfinite(x)
    dist = distance(x,y)
    return dict(elements=y.numel(),different=int((x!=y).sum()),nonfinite=int((~finite).sum()),
                max_ulp=int(dist.max()),over_one=int((dist>1).sum()),
                max_abs=float((x[finite].float()-y[finite].float()).abs().max()) if finite.any() else None)


def main(root,out,design,split):
    ref = definitions(design)
    linear,_,_ = upstream(root)
    base = out/split
    base.mkdir(exist_ok=True)
    records = []
    for i in range(len(FAMILIES)):
        mode,q,z,s,a,c,t = fixture(i,SPLITS[split])
        n,j,_ = q.shape
        k = j*128
        w = ((q-z)*s).view(n,k)
        assert int(w.min())>=-128 and int(w.max())<=127 and int((q*s).max())<=255
        lin = torch.nn.Linear(k,n,bias=False,dtype=torch.float16)
        lin.weight.data = w.half()*c[:,None]
        pack = linear.from_linear(lin,4,128,s1_scale=c,s2_scale=s,zeros=z)
        p,o,b = pack.qweight,pack.s2_zeros,pack.s2_scales
        qs,ws = scalar(out/"scalar.so",p,b,o)
        assert torch.equal(qs,q.reshape(n,k)) and torch.equal(ws,w)
        dot = a.long() @ w.T
        y = epilogue(dot,c,t)
        assert y.isfinite().all()
        args = [a,p,o,b,c,t]
        def decoded(packed=p,offset=o,scale=b,act=a):
            return ref(act,packed,offset,scale,c,t)
        # Convert binary64 directly to binary16. Some torch CPU paths route
        # this cast through float32, concealing the constructed double rounding.
        ideal = torch.from_numpy((dot.numpy().astype(np.float64)*c.numpy().astype(np.float64)
                                  *t.numpy().astype(np.float64)[:,None]).astype(np.float16))
        c_first = ((dot.float()*c.float())*t[:,None].float()).half()
        t_first = ((dot.float()*t[:,None].float())*c.float()).half()
        exact_real = dot.double()*(c.double()*t[:,None].double())
        def compare(candidate):
            metrics = record(candidate,y)
            support = (candidate==y)|(candidate==ideal)|(candidate==c_first)|(candidate==t_first)
            metrics["interval_fail"] = int(interval_fail(candidate, exact_real).sum())
            metrics["outside_set"] = int((~support | ~candidate.isfinite()).sum())
            return metrics
        assert torch.equal(decoded(),y)
        partial = sum(x.int() @ v.int().T for x,v in zip(a.split(128,1),w.split(128,1)))
        valid = {"int32_tiled":compare(epilogue(partial,c,t)),
                 "float64_single_round":compare(ideal),
                 "float32_reassociate":compare(c_first), "float32_token_first":compare(t_first)}
        wrong = {"nibbles":compare(decoded((p<<4)|((p>>4)&15))),
                 "row_major":compare(epilogue(a.long()@(((torch.stack((p&15,(p>>4)&15),-1).reshape(n,j,128)-z)*s).view(n,k).T),c,t)),
                 "group_roll":compare(decoded(offset=o.roll(1,0),scale=b.roll(1,0))),
                 "unsigned_activation":compare(epilogue((a.long()&255)@w.T,c,t)),
                 "zero_sign":compare(decoded(offset=-o)),
                 "early_half_gain":compare((dot.float()*(c[None,:]*t[:,None]).float()).half()),
                 "int16_acc":compare(epilogue(dot.short(),c,t)),
                 "one_step_to_zero":compare(torch.nextafter(y,torch.zeros_like(y)))}
        writes = []
        for fill in (float("nan"),float("inf")):
            dst = torch.full_like(y,fill); dst[:,:-1] = y[:,:-1]
            writes.append(compare(dst))
        wrong["short_write"] = writes[0]
        if mode=="cancel":
            lowp = (a.int()*127).float().numpy().cumsum(axis=1)[:,-1].copy()
            wrong["sequential_fp32"] = compare(epilogue(torch.from_numpy(lowp)[:,None].expand_as(dot),c,t))
        # gain operands are both binary16, thus exact product in binary32;
        # exchange order of these two factors is a genuine equivalent control.
        equivalent = compare((dot.float()*(t[:,None].float()*c.float())).half())
        assert equivalent["different"]==0
        rec = dict(i=i,mode=mode,shape=[a.shape[0],n,k],valid=valid,mutants=wrong,equivalent=equivalent,
                   prefill=[r["nonfinite"] for r in writes],min=float(y.min()),max=float(y.max()),
                   zero=int((y==0).sum()),subnormal=int(((y!=0)&(y.abs()<2**-14)).sum()),
                   dot_range=[int(dot.min()),int(dot.max())])
        records.append(rec)
        torch.save(dict(args=args,gold=y),base/f"{i}.pt")
    (base/"scores.json").write_text(json.dumps(records,indent=2))


if __name__=="__main__":
    torch.set_num_threads(4)
    main(*(Path(x) for x in sys.argv[1:4]),sys.argv[4])
