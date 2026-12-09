"""Three frozen output policies. Common FP32 layout and finite-output preconditions."""
import numpy as np
from qkbench.tasks.c1c2.task import C1C2Task

POLICIES = ('P0','P1','P2')
TASK = C1C2Task('c2')


def verdicts(actual, expected, case):
    official = TASK.check(actual, expected, case)
    if official['failure_category'] in ('wrong_shape_dtype','nonfinite'):
        return dict.fromkeys(POLICIES,False)
    a, e = actual.astype(np.float64), expected.astype(np.float64)
    ok = np.abs(a-e) <= .01 + .01*np.abs(e)
    return dict(P0=official['passed'], P1=bool(ok.all()), P2=100*int(ok.sum()) >= 99*ok.size)
