"""Controlled M3 validation scenarios, not additions to frozen task workloads."""
import numpy as np
from .fixtures import Fixture,group_witness,a8_witness,diagnostic_fixtures,random_pair
from .int8_candidate import OnlineInt8,ExpandedInt8


def positive_cases():
    return diagnostic_fixtures()+list(random_pair((32,16,256),0))


def lifecycle_cases():
    first=group_witness(True);first.name='m3-C1-same-buffer'
    f=a8_witness();x=f.calls[0]['X'].copy();x[0,1]=1.75
    second=Fixture('m3-C2-same-buffer','C2',f.weight,[f.calls[0],{'X':x},f.calls[0]],
                   hardcoded=[np.array([[1]],np.float32),np.array([[2]],np.float32),np.array([[1]],np.float32)])
    changed=group_witness(True);changed.name='m3-changed-W-fresh-prepare'
    changed.weight.sW*=np.float32(2)
    changed.hardcoded=[v*np.float32(2) for v in changed.hardcoded]
    return [first,second,changed]


class FailingOnline(OnlineInt8):
    def run(self,ctx,task,inputs,y):
        super().run(ctx,task,inputs,y)
        raise RuntimeError('controlled exception after INT8 GEMM for release validation')


class FailingExpanded(ExpandedInt8):
    def run(self,ctx,task,inputs,y):
        super().run(ctx,task,inputs,y)
        raise RuntimeError('controlled exception after INT8 GEMM for release validation')
