"""Inputs and verified answers. The C family is generated only by the holdout stage."""
import json
from pathlib import Path
import numpy as np

from qkbench.tasks.base import Case
from qkbench.tasks.c1c2.fixtures import Fixture, random_pair, weight_from_codes
from qkbench.tasks.c1c2.task import C1C2Task, from_fixture
from inventory import ROOT

FAMILIES = ('tie', 'amax', 'zero', 'groups', 'cancel', 'reuse')
SHAPES = ((5,23,384), (6,19,256), (9,17,128), (7,11,384), (2,7,4096), (4,13,256))
C_SHAPES = ((7,21,384), (6,19,256), (11,17,128), (5,11,640), (3,7,4096), (4,13,256))
SEEDS = (901013, 901019, 901021, 901027, 901049)
STABILITY = ('R','S1','S2','S3','S4')


def generated(label):
    held = label == 'C'
    targeted = held or label in ('D','W')
    seed = 602351 if held else 701023 if label == 'W' else 800333 if targeted else SEEDS[STABILITY.index(label)]
    cases = []
    for i, (kind, shape) in enumerate(zip(FAMILIES, C_SHAPES if held else SHAPES, strict=True)):
        m,n,k = shape
        rng = np.random.default_rng([seed,i])
        _, fixture = random_pair(shape, int(rng.integers(2**31)))
        # random_pair injects a zero row. Replace ALL activations for the random control.
        draws = 3 if kind == 'reuse' else 1
        xs = [rng.normal(0,2,(m,k)).astype(np.float16) for _ in range(draws)]
        x = xs[0]
        name = f'{label}-{i}'
        if targeted:
            name += '-' + kind
            if kind == 'tie':
                # Dense exact even/odd half-integers with signed row maxima.
                x[:] = rng.choice([.5, 2.5, -2.5, -1.5],size=x.shape)
                x[:, -1] = rng.choice([-127,127],m)
            elif kind == 'amax':
                maximum = np.resize([1.0029296875,1.013671875],m) * np.exp2(rng.integers(-3,4,m))
                x[:] = maximum[:,None]/2
                x[:,0] = maximum
                name += '-tie'
            elif kind == 'zero':
                x[::2] = 0
                x[1,0] = np.nextafter(np.float16(0),np.float16(1))
                name += '-subnormal'
            elif kind == 'groups':
                x.fill(0)
                x[:,[0,127,128,k-129,k-128,k-1]] = rng.choice([-3,-1,1,3],(m,6))
            elif kind == 'cancel':
                # Each half exceeds 2^24. One odd perturbation survives exact cancellation.
                q = np.full((n,k),15,np.uint8)
                q[:,k//2:] = 1
                q[:,k//2+1] = 2
                fixture.weight = weight_from_codes(q,np.full((n,k//128),17),
                    np.full((n,k//128),8),rng.uniform(.4,1.6,n))
                x[:] = rng.choice([1.,2.,4.],m)[:,None]
            elif kind == 'reuse':
                xs[-1] = x.copy()
        cases.append(from_fixture(Fixture(name,'C2',fixture.weight,[{'X':a} for a in xs],seed=seed),
                                  sample_oracle=True))
    return cases


def write_set(label, cases):
    folder = ROOT/'inputs'/label
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    for i,c in enumerate(cases):
        arrays = dict(c.weights)
        for j,(inp,ref) in enumerate(zip(c.inputs,c.expected,strict=True)):
            arrays[f'x{j}'] = inp['X']
            arrays[f'y{j}'] = ref
        np.savez_compressed(folder/f'{i}.npz', **arrays)
        records.append(dict(name=c.name,tags=c.tags,spec=c.static_spec,calls=len(c.inputs),
                            output_elements=sum(a.size for a in c.expected),
                            activation_elements=sum(v['X'].size for v in c.inputs),
                            weight_elements=sum(v.size for v in c.weights.values())))
    (folder/'index.json').write_text(json.dumps(records,indent=2))


def read_set(label):
    folder = ROOT/'inputs'/label
    cases = []
    for i,r in enumerate(json.loads((folder/'index.json').read_text())):
        with np.load(folder/f'{i}.npz',allow_pickle=False) as z:
            cases.append(Case(r['name'], r['tags'], {k:z[k] for k in ('qW','b','z','sW')},
                [{'X':z[f'x{j}']} for j in range(r['calls'])],
                [z[f'y{j}'] for j in range(r['calls'])],r['spec']))
    return cases


if __name__ == '__main__':
    write_set('A', C1C2Task('c2').cases('dev',0))
    for label in (*STABILITY,'D'):
        write_set(label,generated(label))
