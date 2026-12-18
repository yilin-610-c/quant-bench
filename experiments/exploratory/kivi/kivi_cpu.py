"""CPU-only validation of KIVI's two PyTorch helpers. Pass quant/new_pack.py at the pinned revision.
No imports from Triton, new kernels or the GPU entry point. Only selected function definitions are loaded.
"""
import ast, hashlib, os, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
torch.set_num_threads(1)
revision='876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6'
src=Path(sys.argv[1]).read_bytes().replace(b'\r\n',b'\n')
digest=hashlib.sha256(src).hexdigest()
assert digest=='3678af0e34a0ba18e5d80a4128acf11d4070667c800a15540a16d07253a4f75e'
print('KIVI',revision,digest,torch.__version__,np.__version__)
scope={'torch':torch}
fns={'quant_and_pack_kcache','quant_and_pack_vcache','pack_tensor','unpack_tensor',
     'unpack_and_dequant_kcache','unpack_and_dequant_vcache'}
tree=ast.parse(src)
tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in fns]
assert len(tree.body)==len(fns)
exec(compile(tree,'new_pack.py','exec'),scope)
h=np.float16
def scalar(a):
    # a is [T,D] or [D,T]. Independently process contiguous logical groups along the last axis.
    outer,N=a.shape
    words=np.zeros((outer,N//16),dtype=np.uint32)
    scales=np.zeros((outer,N//32),dtype=h)
    minima=np.zeros_like(scales)
    decoded=np.zeros_like(a)
    for i in range(outer):
        for start in range(0,N,32):
            values=a[i,start:start+32]
            low,high=float(min(values)),float(max(values))
            step=float(h(float(h(high-low))/3))
            assert step>0 and np.isfinite(step)
            scales[i,start//32]=step
            minima[i,start//32]=low
            bins=[max(0,min(3,round(float(h(float(h(float(x)-low))/step))))) for x in values]
            for base in [0,16]:
                packed=sum(4**j*q for j,q in enumerate(bins[base:base+16]))
                words[i,(start+base)//16]=packed
                for j in range(16):
                    code=packed//(4**j)%4
                    decoded[i,start+base+j]=h(float(h(code*step))+low)
    return words,scales,minima,decoded
tot=0
for T in (32,64,96):
    for seed in (11,29):
        rng=np.random.default_rng(seed)
        a=rng.standard_normal((T,128)).astype(h)
        # One same source to isolate the two quantization axes. Not real K/V activations.
        if seed==11:a[:32,0]=np.tile(np.array([1,2,3,4],dtype=h),8)
        tensor=torch.from_numpy(a.copy()).reshape(1,1,T,128)
        decoded=[]
        for side in ('k','v'):
            key=side=='k'
            c,s,m=scope[f'quant_and_pack_{side}cache'](tensor,32,2)
            y=scope[f'unpack_and_dequant_{side}cache'](c,s,m,32,2)
            words,steps,mins,recon=scalar(a.T if key else a)
            # Canonicalize slow PyTorch helper layouts to the last-axis layout required by the fast path.
            cc=c[0,0].numpy().view(np.uint32)
            ss=s[0,0].squeeze(-2 if key else -1).numpy()
            mm=m[0,0].squeeze(-2 if key else -1).numpy()
            if key:cc,ss,mm=cc.T,ss.T,mm.T
            yy=y[0,0].numpy()
            for real,expected in [(cc,words),(ss,steps),(mm,mins),(yy,recon.T if key else recon)]:
                assert real.dtype==expected.dtype and real.shape==expected.shape
                assert real.tobytes()==expected.tobytes(),(side,T,seed)
            if key and seed==11:assert int(cc[0,0])==0xe4e4e4e4
            decoded.append(yy)
            tot+=1
        n=int(np.count_nonzero(decoded[0]!=decoded[1]))
        print('T',T,'seed',seed,'K/V different reconstructed values',n,'of',T*128)
        assert n>0
print('verified',tot,'axis-specific calls; word, scale, min and reconstruction match; first key word 0xe4e4e4e4')
print('No GPU entry point, no residual scheduling and no attention output were tested.')
