"""Exercise the released CUDA entry on an idle, explicitly selected H100."""
import argparse
import json
import sys
from pathlib import Path

import torch

MS = (1,31,32,33,127,128,129)


def exact(a,w,c,t):
    # Each product and every partial integer sum is exactly representable in binary64.
    pieces = []
    for tile in w.split(256):
        dot = (a.double() @ tile.double().T).float()
        start = len(pieces)*256
        pieces.append((dot * (c[start:start+len(tile)].float()*t[:,None].float())).half())
    return torch.cat(pieces,dim=1)


def main(root, mode):
    sys.path.insert(0,str((root/"build").resolve()))
    from r1_qserve_g128 import gemm_forward_cuda
    assert torch.cuda.get_device_name().startswith("NVIDIA H100")
    torch.set_num_threads(4)
    def launch(args,y):
        gemm_forward_cuda(*args,y)
    results = []
    path = root/f"{mode}.json"
    for label in ("o_proj","qkv_proj","down_proj"):
        d = torch.load(root/f"{label}.pt",weights_only=True,map_location="cpu")
        q,z,s,c = d["args"]
        w = d["weight"]
        n,k = w.shape
        dev = [v.cuda() for v in (q,z,s,c)]
        generator = torch.Generator().manual_seed(90210+k+n)
        a = torch.randint(-127,128,(129,k),dtype=torch.int8,generator=generator)
        token = (0.001+torch.rand(129,generator=generator)*0.02).half()
        gold = exact(a,w,c,token)
        for m in MS:
            aa,tt = a[:m].cuda(),token[:m].cuda()
            args = [aa,*dev,tt]
            rec = dict(layer=label,m=m,n=n,k=k)
            if mode=="trace":
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as trace:
                    launch(args,torch.empty((m,n),device="cuda",dtype=torch.half))
                    torch.cuda.synchronize()
                names = {e.name for e in trace.events() if "dense_kernel0<" in e.name}
                rec["kernels"] = sorted(names)
            else:
                out = torch.empty((m,n),device="cuda",dtype=torch.half)
                rec["mismatches"] = []
                rec["prefill_remaining"] = []
                for prefill in (float("nan"),float("inf")):
                    out.fill_(prefill)
                    launch(args,out)
                    torch.cuda.synchronize()
                    y = out.cpu()
                    rec["prefill_remaining"].append(int((~y.isfinite()).sum()))
                    rec["mismatches"].append(int((y!=gold[:m]).sum()))
                if mode=="device":
                    # A delayed producer on a non-blocking PyTorch stream. The
                    # released launch should consume its writes in submission order.
                    delayed = torch.zeros_like(aa)
                    stream = torch.cuda.Stream()
                    torch.cuda.synchronize()
                    with torch.cuda.stream(stream):
                        torch.cuda._sleep(120_000_000)
                        delayed.copy_(aa)
                        launch([delayed,*dev,tt],out)
                        done = torch.cuda.Event()
                        done.record()
                    done.synchronize()
                    torch.cuda.synchronize()
                    y = out.cpu()
                    rec["stream_mismatches"] = int((y!=gold[:m]).sum())
                    rec["stream_zero"] = int((y==0).sum())
                    # Explicit producer wait and default-stream launch as a positive control.
                    launch([delayed,*dev,tt],out)
                    torch.cuda.synchronize()
                    rec["control_mismatches"] = int((out.cpu()!=gold[:m]).sum())
            results.append(rec)
            path.write_text(json.dumps(results,indent=2))
            print(label,m,rec,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("device","trace","memcheck","synccheck"))
    args = p.parse_args()
    main(args.root,args.mode)
