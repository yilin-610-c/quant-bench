import json
import sys
from pathlib import Path
import torch

root = Path(sys.argv[1])
sys.path.insert(0,str((root/"build").resolve()))
from r1_qserve_g128 import gemm_forward_cuda

result = {}
for split in ("dev","cal","hold"):
    scores = []
    for i in range(13):
        d = torch.load(root/split/f"{i}.pt",weights_only=True)
        args = [x.cuda() for x in d["args"]]
        y = torch.full_like(d["gold"],float("nan"),device="cuda")
        gemm_forward_cuda(*args,y)
        torch.cuda.synchronize()
        actual = y.cpu()
        scores.append(dict(i=i,different=int((actual!=d["gold"]).sum()),
                           nonfinite=int((~actual.isfinite()).sum()),total=actual.numel()))
    result[split] = scores
(root/"calibration_gpu.json").write_text(json.dumps(result,indent=2))
