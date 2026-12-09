"""CPU-only checks; no generation or inspection of the confirmation set."""
import hashlib
import numpy as np

from inputs import FAMILIES, STABILITY, generated
from mutants import WITNESS, outputs
from policies import verdicts
from summarize_shadow import classify, compare


def test_policy_boundaries():
    e = np.zeros((1,100),np.float32)
    a = e.copy()
    a[0,0] = .5
    assert verdicts(a,e,None)==dict(P0=False,P1=False,P2=True)
    a[0,1] = .5
    assert not verdicts(a,e,None)['P2']
    a.fill(.005)
    assert verdicts(a,e,None)==dict(P0=False,P1=True,P2=True)
    assert not any(verdicts(a.astype(np.float64),e,None).values())
    a[0,0] = np.nan
    assert not any(verdicts(a,e,None).values())
    e.fill(1)
    a[:] = e.view(np.uint32).__add__(2).view(np.float32)
    assert verdicts(a,e,None)['P0']
    assert not verdicts(np.nextafter(a,np.float32(np.inf)),e,None)['P0']


def test_denominators():
    missing=[dict(invalid=True)]
    ok=[dict(invalid=False,P0=True,P1=True)]
    no=[dict(invalid=False,P0=True,P1=False)]
    assert classify(missing,'P1')=='unavailable'
    assert compare(dict(a=ok,b=no,c=missing),'P1')==dict(
        accept=1,reject=1,unavailable=1,p0_accept=2,disagree=1,disagreement_rate=.5)


def test_matched_families_and_witnesses():
    def shapes(cases):
        return [[(c.static_spec['N'],x['X'].shape) for x in c.inputs] for c in cases]
    reference = generated('D')
    signatures=set()
    for label in STABILITY:
        trial=generated(label)
        assert shapes(trial)==shapes(reference)
        assert all(not np.any(np.all(x['X']==0,axis=1)) for c in trial for x in c.inputs)
        signatures.add(hashlib.sha256(trial[0].inputs[0]['X'].tobytes()).digest())
    assert len(signatures)==5 and len(reference)==len(FAMILIES)
    for m,i in WITNESS.items():
        y=outputs(reference[i],0)[m]
        assert (not np.array_equal(y,reference[i].expected[0])) == (m!='M4')
