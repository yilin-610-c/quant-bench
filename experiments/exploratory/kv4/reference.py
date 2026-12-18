"""Independent, single-request pure-dense KV4 step. The caller supplies K/V page IDs."""
import numpy as np

SIZE=34816

def rotate(x, pos):
    phase=pos * np.power(500000., -np.arange(64)/64)
    c,s=np.cos(phase),np.sin(phase)
    a,b=np.split(x.astype(np.float64),2,-1)
    return np.concatenate([a*c-b*s,b*c+a*s],-1).astype(np.float16)

def encode(x):
    v=x.astype(np.float32)
    low,high=v.min(-1),v.max(-1)
    if not np.isfinite(v).all() or (low==high).any():
        raise ValueError("outside nonconstant finite domain")
    scale=((high-low)/15).astype(np.float16)
    zero=(-15*low/(high-low)).astype(np.float16)
    if (scale<=0).any() or not np.isfinite(scale).all() or not np.isfinite(zero).all():
        raise ValueError("invalid FP16 metadata")
    q=np.rint(v*(1/scale.astype(np.float32))[...,None]+zero[...,None]).clip(0,15).astype(np.uint8)
    return q[...,0::2] | (q[...,1::2]<<4),scale,zero

def decode(packed,scale,zero):
    q=np.stack([packed&15,packed>>4],-1).reshape(*packed.shape[:-1],128)
    bias=(-scale*zero).astype(np.float16)
    return (q*scale[...,None].astype(np.float32)+bias[...,None]).astype(np.float16)

def fields(page):
    return (page[:32768].reshape(8,64,64),
            page[32768:33792].view('<f2').reshape(8,64),
            page[33792:SIZE].view('<f2').reshape(8,64))

def history(pages,indices,n):
    if n==0:
        return np.empty((8,0,128),dtype=np.float16)
    pieces=[]
    for j in range((n+63)//64):
        count=min(n-64*j,64)
        a,s,z=fields(pages[indices[j]])
        if (s[:,:count]<=0).any():
            raise ValueError("missing history scale")
        pieces.append(decode(a[:,:count],s[:,:count],z[:,:count]))
    return np.concatenate(pieces,1)

def step(qkv, pages, ids, n):
    """Read previous slots, append at n, return float64 attention and a new byte buffer."""
    if (qkv.shape!=(6144,) or qkv.dtype!=np.float16 or not np.isfinite(qkv).all()
        or pages.dtype!=np.uint8 or pages.ndim!=2 or pages.shape[1]<SIZE
        or ids.ndim!=2 or ids.shape[0]!=2 or ids.dtype.kind not in "iu"
        or not 0<=n<ids.shape[1]*64 or np.min(ids)<0 or np.max(ids)>=len(pages)
        or np.unique(ids).size!=ids.size):
        raise ValueError("invalid projection or page table")
    q0,k0,v=np.split(qkv.reshape(48,128),[32,40])
    q,k=rotate(q0,n),rotate(k0,n)
    updated=pages.copy()
    store=[]
    for j,current in enumerate([k,v]):
        hist=history(pages,ids[j],n)
        store.append(np.concatenate([hist,current[:,None]],axis=1).astype(np.float64))
        for dst,src in zip(fields(updated[ids[j,n//64]]),encode(current)):
            dst[:,n%64]=src
    # Four Q heads share one KV head. The current token still uses floating K,V.
    scores=(q.astype(np.float64).reshape(8,4,128)@store[0].transpose(0,2,1))/np.sqrt(128.)
    p=np.exp(scores-scores.max(-1,keepdims=True))
    p/=p.sum(-1,keepdims=True)+1e-6
    return (p@store[1]).reshape(32,128),updated

def append_mask(shape,ids,n):
    mask=np.zeros(shape,np.uint8)
    for idx in ids[:,n//64]:
        slot=np.arange(8)*64+n%64
        mask[idx,(64*slot[:,None]+np.arange(64))]=1
        for offset in (32768,33792):
            mask[idx,offset+2*slot[:,None]+np.arange(2)]=1
    return mask!=0
