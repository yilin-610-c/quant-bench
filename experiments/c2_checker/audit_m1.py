"""Check the literal RN32(127/amax) multiplier against frozen CPU M1 outputs.

Only read archived inputs; do not generate/open a holdout or replay candidates.
The frozen tables stay intact. Save a replacement Y only when its codes differ.
"""
import csv
import json
from collections import Counter
import numpy as np
import torch

from qkbench.baselines.c1c2.int8_ops import quantize_activation
from qkbench.baselines.c1c2.torch_candidate import TorchCandidate
from qkbench.types import Weight
from inputs import ROOT, read_set
from mutants import WITNESS
from policies import POLICIES, verdicts
from summarize_shadow import table


def audit():
    dest = ROOT/'m1_audit'
    dest.mkdir(exist_ok=False)
    differences, changes = [], Counter()
    for label in ('W','A','R','D','C'):
        rows = json.loads((ROOT/'mutants'/label/'results.json').read_text())
        frozen = {(r['case'],r['call']):r for r in rows if r['mutant']=='M1'}
        for i,c in enumerate(read_set(label)):
            for j,(inp,expected) in enumerate(zip(c.inputs,c.expected,strict=True)):
                x = torch.from_numpy(inp['X']).float()
                maximum = x.abs().amax(1)
                den = torch.where(maximum==0,torch.ones_like(maximum),maximum)
                # NumPy f32 division independently verifies the tensor/tensor quotient.
                gain = torch.full_like(den,127) / den
                np.testing.assert_array_equal(gain.numpy(),np.float32(127)/den.numpy())
                direct = (x*gain[:,None]).round().clamp(-127,127).to(torch.int8)
                old = (x*(127/den)[:,None]).round().clamp(-127,127).to(torch.int8)
                if torch.equal(direct,old):
                    continue
                base = TorchCandidate('cpu')
                ctx = base.prepare(Weight(**{k:torch.from_numpy(v) for k,v in c.weights.items()}),c.static_spec)
                _,scale = quantize_activation(x)
                def decode(a):
                    return ((a.double() @ ctx['r'].T)*scale.double()[:,None]*ctx['sW']).float().numpy()
                with np.load(ROOT/'mutants'/label/f'{i}-{j}.npz') as f:
                    np.testing.assert_array_equal(decode(old),f['M1'])
                y = decode(direct)
                np.save(dest/f'{label}-{i}-{j}.npy',y,allow_pickle=False)
                before = frozen[i,j]
                after = dict(triggered=not np.array_equal(y,expected),decisions=verdicts(y,expected,c))
                differences.append(dict(suite=label,case=i,call=j,changed_codes=int((old!=direct).sum()),
                                        before=before,after=after))
                if label=='W' and i==WITNESS['M1']:
                    assert before['triggered']==after['triggered']
                for tag in ('',*c.tags):
                    changes[label,tag,'triggered'] += int(after['triggered'])-int(before['triggered'])
                    for p in POLICIES:
                        changes[label,tag,p] += (int(after['triggered'] and after['decisions'][p])
                                                -int(before['triggered'] and before['decisions'][p]))
    (dest/'differences.json').write_text(json.dumps(differences,indent=2))
    for filename in ('mutants.csv','mutant_tags.csv'):
        corrected = []
        for stage in ('development','confirmation'):
            with (ROOT/stage/filename).open() as f:
                for row in csv.DictReader(f):
                    if row['mutant']=='M1':
                        prefix = row['suite'],row.get('tag','')
                        active = int(row['triggered'])+changes[(*prefix,'triggered')]
                        misses = int(row['misses'])+changes[(*prefix,row['policy'])]
                        row.update(triggered=active,misses=misses,miss_rate=misses/active if active else None)
                    corrected.append(row)
        table(dest/filename,corrected)
    print('Calls with different codes:',[(r['suite'],r['case'],r['call']) for r in differences])


if __name__ == '__main__':
    audit()
