"""H100 development replay. Only private directories hold model tensors and page bytes."""
from pathlib import Path
import os, sys, time, json, hashlib, subprocess
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"src"))
from qkbench.harness.gpu_state import preflight, inventory, idle
sys.path.insert(0,str(Path("data/build").resolve()))
import fused_attention_pure_dense as native

def call(x, table, lengths):
    b = x.shape[0]
    q,k,v = [t.view(b,-1,128) for t in x.split((4096,1024,1024),1)]
    return native.single_query_attention(q,k,v,table,lengths,None,8192,64,512,
            int(lengths.max()),128,500000.,True,True,True)

def run():
    src=Path("data/projected")
    docs=[json.loads(line) for line in (src/"manifest.jsonl").read_text().splitlines()]
    docs=[d for d in docs if d["split"]=="dev"]
    arrays=[np.load(src/d["file"],allow_pickle=False) for d in docs]
    assert all(hashlib.sha256(v.tobytes()).hexdigest()==d["sha256"] for d,v in zip(docs,arrays))
    b=len(docs)
    assert b==4
    cards=inventory(subprocess.check_output(["nvidia-smi","-q","-x"],text=True))
    free=next((x["gpu"] for x in cards if idle(x)),None)
    if free is None: raise RuntimeError("No free GPU")
    os.environ["CUDA_VISIBLE_DEVICES"]=str(free)
    name=torch.cuda.get_device_name()
    assert "H100" in name
    time.sleep(2)
    preflight()
    x=torch.from_numpy(np.stack(arrays,0)).cuda()
    ids=np.random.default_rng(716).permutation(b*2*128).reshape(b,2,128)
    pages=torch.zeros((ids.size,34816+256),device="cuda",dtype=torch.uint8)
    pages[:,34816:]=91
    table=pages.data_ptr()+torch.tensor(ids,device="cuda")*pages.stride(0)
    ids2=torch.tensor(ids[:,:,:2],device="cuda")
    outputs=[]; states=[]; mixed=[]
    for i in range(67):
        u=x[:,i].contiguous()
        lens=torch.full((b,),i+1,dtype=torch.int32,device="cuda")
        outputs.append(call(u,table,lens))
        states.append(pages[ids2])
        assert torch.equal(u,x[:,i])
    # Reconstruct a batch whose requests stop at four distinct history lengths.
    ix=torch.arange(b,device="cuda")
    at=torch.tensor([1,63,64,65],device="cuda")
    pages[ids2]=torch.stack(states)[at-1,ix]
    mix=call(x[ix,at],table,(at+1).int())
    torch.cuda.synchronize()
    assert torch.equal(table,pages.data_ptr()+torch.tensor(ids,device="cuda")*pages.stride(0))
    assert (pages[:,34816:]==91).all() and not pages[torch.tensor(ids[:,:,2:],device="cuda"),:34816].any()
    assert torch.equal(x.cpu(),torch.from_numpy(np.stack(arrays,0)))
    out=Path("data/native")
    out.mkdir(exist_ok=True)
    if "--recheck" in sys.argv:
        import ctypes
        prev=np.load(out/"steps.npz",allow_pickle=False)
        assert np.array_equal(prev["outputs"],torch.stack(outputs).cpu().numpy())
        assert np.array_equal(prev["states"],torch.stack(states).cpu().numpy())
        assert np.array_equal(prev["mixed"],mix.cpu().numpy())
        assert np.array_equal(prev["mixed_states"],pages[ids2].cpu().numpy())
        k=x[:,:,4096:5120].contiguous()
        r=torch.empty_like(k,dtype=torch.float32)
        inspect=ctypes.CDLL(str(Path("data/rope.so").resolve())).inspect
        inspect.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
        assert inspect(k.data_ptr(),r.data_ptr(),b,67)==0
        with (out/"rotated.npy").open("xb") as f:
            np.save(f,r.cpu().numpy())
        print("Repeat matched all saved outputs and pages")
        return
    with (out/"steps.npz").open("xb") as f:
        np.savez_compressed(f,outputs=torch.stack(outputs).cpu().numpy(),states=torch.stack(states).cpu().numpy(),
           mixed=mix.cpu().numpy(),mixed_states=pages[ids2].cpu().numpy(),positions=at.cpu().numpy(),
           sha256=[d["sha256"] for d in docs],ids=ids)
    print(name, "step outputs",len(outputs)*b, "mixed",b,
          "finite",bool(torch.stack(outputs).isfinite().all() and mix.isfinite().all()))
if __name__=="__main__": run()
