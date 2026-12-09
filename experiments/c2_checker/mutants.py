"""Isolated CPU mutations of the confirmed Torch FP64 path; retain complete Y arrays."""
import json
import numpy as np
import torch

from qkbench.baselines.c1c2.torch_candidate import TorchCandidate
from qkbench.baselines.c1c2.int8_ops import quantize_activation
from qkbench.types import Weight
from inputs import ROOT, generated, read_set
from policies import verdicts

WITNESS = {'M1':1, 'M2':4, 'M3':0, 'M4':2, 'M5':3}


def outputs(case, index):
    candidate = TorchCandidate('cpu')
    w = Weight(**{k:torch.from_numpy(v) for k,v in case.weights.items()})
    ctx = candidate.prepare(w,case.static_spec)
    x = torch.from_numpy(case.inputs[index]['X'])
    y = torch.empty(case.expected[index].shape,dtype=torch.float32)
    candidate.run(ctx,'C2',{'X':x},y)
    np.testing.assert_array_equal(y.numpy(),case.expected[index])
    a,s = quantize_activation(x)
    x32 = x.float()
    maximum = x32.abs().amax(1)
    r = ctx['r']
    values = {}
    for mutant in WITNESS:
        codes,scale,outer = a,s,ctx['sW']
        if mutant == 'M1':
            gain = 127 / torch.where(maximum==0,torch.ones_like(maximum),maximum)
            codes = torch.round(x32*gain[:,None]).clamp(-127,127).to(torch.int8)
        elif mutant == 'M3':
            q = x32/s[:,None]
            codes = (q.sign() * (q.abs().floor() + ((q.abs()-q.abs().floor())>=.5))).clamp(-127,127).to(torch.int8)
        elif mutant == 'M4':
            scale = torch.where(maximum==0,torch.zeros_like(s),s)
            codes = torch.round(x32/scale[:,None]).clamp(-127,127).to(torch.int8)
        elif mutant == 'M5':
            outer = torch.ones_like(outer)
        a64 = codes.double()
        if mutant == 'M2':
            half = r.shape[1]//2
            left = (a64[:,:half] @ r[:,:half].T).float()
            right = (a64[:,half:] @ r[:,half:].T).float()
            dot = (left + right).double()
        else:
            dot = a64 @ r.T
        values[mutant] = (dot * scale.double()[:,None] * outer).float().numpy()
    return values


def run(label,cases):
    folder = ROOT/'mutants'/label
    folder.mkdir(parents=True,exist_ok=False)
    records = []
    for i,c in enumerate(cases):
        for j,ref in enumerate(c.expected):
            ys = outputs(c,j)
            np.savez_compressed(folder/f'{i}-{j}.npz', **ys)
            for name,y in ys.items():
                records.append(dict(mutant=name,case=i,call=j,tags=c.tags,
                    triggered=not np.array_equal(y,ref), decisions=verdicts(y,ref,c)))
    (folder/'results.json').write_text(json.dumps(records,indent=2))
    return records


if __name__ == '__main__':
    from inputs import write_set
    witnesses = generated('W')
    write_set('W',witnesses)
    rows = run('W',witnesses)
    eligible = {m:any(r['triggered'] for r in rows if r['mutant']==m and r['case']==i)
                for m,i in WITNESS.items()}
    (ROOT/'mutants/eligible.json').write_text(json.dumps(eligible,indent=2))
    for suite in ('A','R','D'):
        run(suite,read_set(suite))
    print('Designated witnesses',eligible)
