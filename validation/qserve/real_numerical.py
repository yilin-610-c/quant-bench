"""Apply the locked interval and tensor reference to the real-layer CUDA fixtures."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from common import definitions, epilogue
from numerical import interval_fail

root = Path(sys.argv[1])
ref = definitions(Path(__file__).with_name("draft_reference.py"))
torch.set_num_threads(4)
rows = []
for label in ("o_proj","qkv_proj","down_proj"):
    d = torch.load(root/f"{label}.pt",weights_only=True)
    q,o,s,c = d["args"]
    w = d["weight"]
    n,k = w.shape
    g = torch.Generator().manual_seed(90210+k+n)
    a = torch.randint(-127,128,(129,k),dtype=torch.int8,generator=g)
    t = (0.001+torch.rand(129,generator=g)*0.02).half()
    y = ref(a,q,o,s,c,t)
    dot = torch.cat([a.double()@part.double().T for part in w.split(256)],dim=1)
    real = dot*(c.double()*t[:,None].double())
    ideal = torch.from_numpy(real.numpy().astype(np.float16))
    candidate = ((dot.float()*c.float())*t[:,None].float()).half()
    rows.append(dict(layer=label,total=y.numel(),reference_vs_oracle=int((y!=epilogue(dot,c,t)).sum()),
                     interval_fail=[int(interval_fail(v,real).sum()) for v in (y,ideal,candidate)],
                     ideal_diff=int((y!=ideal).sum()),reassociate_diff=int((y!=candidate).sum())))
(root/"real_numerical.json").write_text(json.dumps(rows,indent=2))
