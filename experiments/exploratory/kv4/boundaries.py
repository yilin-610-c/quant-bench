"""Mixed lengths spanning two page boundaries. Numerical inputs from dev; history is synthetic."""
from pathlib import Path
import sys,hashlib,json,time,os,subprocess
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from upstream import call, preflight, idle, inventory
from reference import fields,encode,rotate,step,append_mask,SIZE

def start():
    cards=inventory(subprocess.check_output(["nvidia-smi","-q","-x"],text=True))
    os.environ["CUDA_VISIBLE_DEVICES"]=str(next(x["gpu"] for x in cards if idle(x)))
    assert "H100" in torch.cuda.get_device_name()
    time.sleep(2)
    preflight()

def build(seq,n):
    # Fill even unused slots with finite nonzero data so masking is observable.
    pages=np.full((2,3,SIZE+256),53,np.uint8)
    pages[:,:,SIZE:]=91
    for t,x in enumerate(seq[:n]):
        for kv,block in enumerate([rotate(x[4096:5120].reshape(8,128),t),x[5120:].reshape(8,128)]):
            for dst,src in zip(fields(pages[kv,t//64]),encode(block)):
                dst[:,t%64]=src
    return pages

def run():
    folder=Path("data/projected")
    records=[json.loads(l) for l in (folder/"manifest.jsonl").read_text().splitlines()]
    parts=[]
    for r in records:
        if r["split"]!="dev": continue
        v=np.load(folder/r["file"])
        assert hashlib.sha256(v.tobytes()).hexdigest()==r["sha256"]
        parts.append(v)
    lens=np.array([63,64,65,127,128,129])
    seqs=[np.concatenate([parts[i%4],parts[(i+1+i//4)%4]]) for i in range(len(lens))]
    initial=np.stack([build(s,n) for s,n in zip(seqs,lens)])
    b=len(lens)
    ids=np.random.default_rng(913).permutation(b*2*128).reshape(b,2,128)
    start()
    physical=torch.full((ids.size,SIZE+256),53,dtype=torch.uint8,device="cuda")
    physical[:,SIZE:]=91
    idx=torch.tensor(ids[:,:,:3],device="cuda")
    physical[idx]=torch.from_numpy(initial).cuda()
    p=physical.data_ptr()+torch.tensor(ids,device="cuda")*physical.stride(0)
    local=np.arange(6).reshape(2,3)
    old=initial.reshape(b,6,-1)
    results=[]
    for advance in (0,1):
        lengths=lens+advance
        x=np.stack([s[n] for s,n in zip(seqs,lengths)])
        u=torch.from_numpy(x).cuda()
        counts=torch.tensor(lengths+1,dtype=torch.int32,device="cuda")
        out=call(u,p,counts).cpu().numpy()
        assert np.array_equal(u.cpu().numpy(),x) and np.array_equal(counts.cpu().numpy(),lengths+1)
        assert torch.equal(p,physical.data_ptr()+torch.tensor(ids,device="cuda")*physical.stride(0))
        assert (physical[:,SIZE:]==91).all()
        assert (physical[torch.tensor(ids[:,:,3:],device="cuda"),:SIZE]==53).all()
        new=physical[idx].cpu().numpy().reshape(b,6,-1)
        for i,n in enumerate(lengths):
            y,ref=step(x[i],old[i],local,n)
            mask=append_mask(old[i].shape,local,n)
            assert np.isfinite(out[i]).all() and np.isfinite(y).all()
            results.append(dict(history=int(n),readback=bool(advance),
                         other_changes=int(np.count_nonzero((old[i]!=new[i])&~mask)),
                         append_byte_differences=int(np.count_nonzero((ref!=new[i])&mask)),
                         abs_max=float(np.abs(out[i]-y).max()),
                         relative_l2=float(np.linalg.norm(out[i]-y)/np.linalg.norm(y))))
        old=new
    Path("data/edges.json").write_text(json.dumps(dict(
        provenance="synthetic histories from concatenated dev projections, caller-built initial cache",
        initial_lengths=lens.tolist(),results=results),indent=2)+"\n")
    print("Requests checked",len(results),"including readback")
if __name__=="__main__":
    run()
