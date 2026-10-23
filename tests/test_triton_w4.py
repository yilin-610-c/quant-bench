import os
import subprocess
import sys
from types import SimpleNamespace
import pytest
import torch
from qkbench.tasks.c1c2.spec import ROOT, UnsupportedBackend
from qkbench.baselines.c1c2.triton_w4_candidate import TritonW4, check_shape
from qkbench.harness.memory import inventory_metric
from qkbench.tasks.c1c2.fixtures import random_pair


def test_cpu_candidate_rejection_does_not_import_triton():
    script="""
import sys
from qkbench.baselines.c1c2.triton_w4_candidate import TritonW4
from qkbench.tasks.c1c2.spec import UnsupportedBackend
sys.modules['triton']=None
try:TritonW4('cpu')
except UnsupportedBackend:pass
else:raise AssertionError('No CPU fallback allowed')
assert 'qkbench.baselines.c1c2.triton_w4_kernel' not in sys.modules
"""
    subprocess.run([sys.executable,'-c',script],env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES=''),check=True)


@pytest.mark.parametrize('shape',[(1,1,128),(17,33,384),(64,4096,4096)])
def test_shape_support_has_no_external_tile_restriction(shape):
    m,n,k=shape;check_shape({'M':m,'N':n,'K':k},n,k)


def test_overflow_is_backend_unsupported_not_task_invalid():
    with pytest.raises(UnsupportedBackend):check_shape({'M':1,'N':1,'K':132224},1,132224)


def test_prepare_only_borrows_weights_and_compiles_static_descriptors(monkeypatch,tmp_path):
    class MockTensor:
        def __init__(self,dtype):self.dtype=dtype
    seen=[]
    compiled=SimpleNamespace(hash='compiled-test',asm={'ptx':'test ptx'},metadata=SimpleNamespace(shared=0),n_regs=None,n_spills=None)
    class Kernel:
        def warmup(self,*args,**kwargs):seen.append((args,kwargs));return compiled
    monkeypatch.setitem(sys.modules,'triton',SimpleNamespace(__version__='3.6.0'))
    monkeypatch.setitem(sys.modules,'triton.runtime.jit',SimpleNamespace(MockTensor=MockTensor))
    monkeypatch.setitem(sys.modules,'qkbench.baselines.c1c2.triton_w4_kernel',SimpleNamespace(packed_w4_dot=Kernel()))
    from qkbench.tasks.c1c2.spec import Weight
    f=random_pair((17,33,384),0)[0];w=Weight(*(torch.as_tensor(v) for v in f.weight.arrays().values()))
    c=TritonW4();ctx=c.prepare(w,{'M':17,'N':33,'K':384})
    assert all(ctx[k] is v for k,v in w.arrays().items())
    assert inventory_metric(ctx,'cpu',w.arrays())['value']==0
    assert all(isinstance(x,MockTensor) for x in seen[0][0][4:8])
    assert seen[0][1]['WRITE_D'] is False and c.compile_observations[0]['wall_ms']>=0
    assert len(c.save_artifacts(tmp_path))==1
    c.release(ctx);assert ctx=={} and not c.compiled
