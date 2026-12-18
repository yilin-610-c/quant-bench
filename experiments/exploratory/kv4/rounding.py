"""Can the original CUDA rotary path explain the one K metadata discrepancy?"""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reference import encode,fields,rotate

src=Path(sys.argv[1])
doc=[json.loads(line) for line in (src/'projected/manifest.jsonl').read_text().splitlines()]
x=np.load(src/'projected'/[r for r in doc if r["split"]=="dev"][1]['file'])
probe=np.load(src/'native/rotated.npy').reshape(4,67,8,128)
cache=np.load(src/'native/steps.npz')['states']
counts=np.zeros(3,dtype=np.int64)
for b in range(4):
    for n in range(67):
        got=fields(cache[n,b,0,n//64])
        rec=encode(probe[b,n].astype(np.float16))
        counts+=[int(np.count_nonzero(f[:,n%64]!=e)) for f,e in zip(got,rec)]
a,b=x[32,4096+39].astype(float),x[32,4096+103].astype(float)
angle=32./500000.**(39/64)
y=a*np.sin(angle)+b*np.cos(angle)
z=float(probe[1,32,0,103])
pair=[float(np.float16(row)) for row in (y,z)]
key=x[32,4096:4224].reshape(1,128)
zero_ref=float(encode(rotate(key,32))[2][0])
assert pair[1]==float(np.nextafter(np.float16(y),np.float16(np.inf)))
witness=dict(step=32,sequence=1,head=0,channel=103,rotary_fp64=y,half_midpoint=sum(pair)/2,
    upstream_helper_fp32=z,after_fp16=pair,zero_fp64_path=zero_ref,
    zero_native=float(fields(cache[32,1,0,0])[2][0,32]),
    mismatches_after_replacing_rotation_only=dict(zip(["packed_bytes","scale","zero"],counts.tolist())))
Path(sys.argv[2]).write_text(json.dumps(witness,indent=2)+"\n")
print(witness)
