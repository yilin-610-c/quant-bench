import copy
import importlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from c1c2_prototype.spec import ROOT,CONTRACT,POLICY,UnsupportedBackend,digest_bytes,digest_json
from c1c2_prototype.candidates import load_candidate
from c1c2_prototype.triton_w4_candidate import TritonW4,check_shape
from c1c2_prototype.measurement import inventory_metric
from c1c2_prototype.measurement_study import schedule
from c1c2_prototype.study_fixtures import profile
from c1c2_prototype.study_summary import summarize
from c1c2_prototype.pilot_tools import export_package,sanitize_feedback,budget_check,launch_readiness
from c1c2_prototype.fixtures import random_pair
from c1c2_prototype.runner import verified_expectations
from c1c2_prototype.milestone5_cases import correctness_cases


def config():return profile(ROOT/'configs/measurement_study_m5.json')


def test_cpu_candidate_rejection_does_not_import_triton():
    script="""
import sys
from c1c2_prototype.candidates import load_candidate
from c1c2_prototype.spec import UnsupportedBackend
sys.modules['triton']=None
try:load_candidate('triton_w4','cpu')
except UnsupportedBackend:pass
else:raise AssertionError('No CPU fallback allowed')
assert 'c1c2_prototype.triton_w4_kernel' not in sys.modules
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
    monkeypatch.setitem(sys.modules,'c1c2_prototype.triton_w4_kernel',SimpleNamespace(packed_w4_dot=Kernel()))
    from c1c2_prototype.spec import Weight
    f=random_pair((17,33,384),0)[0];w=Weight(*(torch.as_tensor(v) for v in f.weight.arrays().values()))
    c=TritonW4();ctx=c.prepare(w,{'M':17,'N':33,'K':384})
    assert all(ctx[k] is v for k,v in w.arrays().items())
    assert inventory_metric(ctx,'cpu',w.arrays())['value']==0
    assert all(isinstance(x,MockTensor) for x in seen[0][0][4:8])
    assert seen[0][1]['WRITE_D'] is False and c.compile_observations[0]['wall_ms']>=0
    assert len(c.save_artifacts(tmp_path))==1
    c.release(ctx);assert ctx=={} and not c.compiled


def test_three_way_counterbalance_uses_all_permutations():
    cfg=config();orders=schedule(cfg)
    assert {tuple(o) for o in orders}==set(itertools.permutations(cfg['candidates']))
    assert orders==schedule(cfg)
    for candidate in cfg['candidates']:
        assert all(sum(o[p]==candidate for o in orders)==2 for p in range(3))


def tri_study(root):
    from tests.test_measurement_study import complete_synthetic_study,attach_resource_evidence,write_synthetic_run_identity
    complete_synthetic_study(root)
    cfg=config();cfg.update(rounds=2,iterations=2,warmup=1)
    originals=list((root/'jobs').glob('*/result.json'));records=[]
    for path in originals:
        r=json.loads(path.read_text());r['protocol'].update(measurement_profile=cfg,profile_sha256=digest_json(cfg))
        calls=1+cfg['warmup']+(cfg['rounds']*cfg['iterations'] if r['study']['pass']=='latency' else 1)
        r['study']['order']=schedule(cfg)[r['study']['block']]
        r['diagnostics']['candidate_telemetry']={'gemm_calls':calls,
            'reconstruction_calls':calls if r['candidate']['id']=='int8_online' else 1,
            'last_gemm':{'operator':'aten::_int_mm','A_dtype':'torch.int8','B_dtype':'torch.int8','D_dtype':'torch.int32','device':'cuda:0'}}
        path.write_text(json.dumps(r));records.append((path,r))
        if r['candidate']['id']=='int8_online':
            dest=root/'jobs'/path.parent.name.replace('int8_online','triton_w4');dest.mkdir()
            third=copy.deepcopy(r);third['candidate']['id']='triton_w4';third['record_id']=dest.name
            third['samples']=[dict(v,gpu_ms=1.,wall_ms=2.) for v in third['samples']]
            third['diagnostics']['candidate_telemetry']={'launch_calls':calls,'weight_global_intermediates':[],
                'last_gemm':{'operator':'triton::packed_w4_dot','fallback':False,'dot_A_dtype':'int8','dot_weight_dtype':'int8',
                'accumulator_dtype':'int32','global_weight_expansion':False,'global_D':False,'device':'cuda:0','prepare_kernel_match':True}}
            ptx=dest/'synthetic.ptx';ptx.write_text('// synthetic evidence for checker tests only: s32.s8.s8.s32')
            third['artifacts'].append({'role':'compiled_kernel','path':str(ptx),'sha256':digest_bytes(ptx.read_bytes())})
            attach_resource_evidence(third,dest);(dest/'result.json').write_text(json.dumps(third))
    write_synthetic_run_identity(root,records[0][1])
    (root/'schedule.json').write_text(json.dumps(list(range(21))))


def test_three_way_comparison_requires_all_memory_and_never_uses_partial_blocks(tmp_path):
    tri_study(tmp_path);s=summarize(tmp_path);entry=s['comparisons'][0]
    assert s['execution_complete'] and entry['memory_complete'] and entry['complete_paired_blocks']==6
    assert entry['pairwise']['triton_w4_vs_int8_expanded']['gpu_ms']['left_over_right_ratio']['median']==.5
    p=tmp_path/'jobs/triton_w4-0-memory/result.json';p.unlink()
    s=summarize(tmp_path);assert not s['execution_complete']
    assert not s['comparisons'][0]['memory_complete']
    assert s['comparisons'][0]['pairwise']['triton_w4_vs_int8_expanded']['gpu_ms']['left']['value'] is None


def test_actual_comparison_schedule_has_84_workers_without_gpu(tmp_path,monkeypatch):
    from c1c2_prototype import measurement_study as cli
    fixtures=tmp_path/'fixtures';fixtures.mkdir();(fixtures/'data').write_bytes(b'test')
    cfg=config();items=[]
    for m in [1,64]:
        for task in ['C1','C2']:
            items.append({'name':f'M{m}-{task}','task':task,'path':'data','sha256':digest_bytes(b'test'),
                'weight_sha256':'w','axes':{'M':m,'N':4096,'K':4096},'seed':0,'pair_id':'pair','assurance':{}})
    (fixtures/'index.json').write_text(json.dumps({'profile_sha256':digest_json(cfg),'policy_sha256':digest_json(POLICY),'cases':items}))
    out=tmp_path/'comparison';out.mkdir()
    monkeypatch.setattr(cli,'guarded_command',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('no GPU in CPU test')))
    with pytest.raises(RuntimeError,match='no GPU'):cli.compare(SimpleNamespace(fixtures=fixtures,output=out,device_uuid='test',weight_size='4096'),cfg,0,{})
    planned=json.loads((out/'schedule.json').read_text())
    assert len(planned)==84 and sum(x['pass']=='memory' for x in planned)==12


def test_export_is_self_contained_exact_contract_and_no_research_code(tmp_path):
    out=tmp_path/'export';manifest=export_package(out)
    assert digest_bytes((out/'contracts'/CONTRACT.name).read_bytes())==digest_bytes(CONTRACT.read_bytes())
    for name,h in manifest['files'].items():assert digest_bytes((out/name).read_bytes())==h
    forbidden={'oracle.py','reference.py','triton_w4_kernel.py','int8_ops.py','actual_outputs.npz'}
    assert not any(p.name in forbidden for p in out.rglob('*'))
    subprocess.run([sys.executable,'-c','import api,submission; assert submission.Candidate.backend=="torch"'],
                   cwd=out,env=dict(os.environ,PYTHONPATH='',CUDA_VISIBLE_DEVICES=''),check=True)
    with pytest.raises(FileExistsError):export_package(out)


def feedback_record():
    return {'candidate':{'source_sha256':'candidate'},'execution':{'status':'completed','failure_category':None,'reason':'SECRET'},
        'diagnostics':{'release_completed':True,'private':'SECRET'},'correctness':{'status':'pass','cases':[{'max_ulps':1,'max_absolute_error':.25,'hidden_input':'SECRET'}]},
        'metrics':{'run_wall':{'status':'measured','value':2.,'unit':'ms','evidence':'SECRET'},
                   'persistent_extra_device_bytes':{'status':'derived','value':0,'unit':'bytes'}}}


def test_feedback_no_private_text_and_admission_is_independent_gate():
    r=feedback_record();f=sanitize_feedback(r)
    assert 'SECRET' not in json.dumps(f) and f['max_ulps']==1
    assert f['metrics']['run_wall']['value'] is None
    f=sanitize_feedback(r,{'source_sha256':'candidate','status':'passed_review'})
    assert f['metrics']['run_wall']['value']==2 and f['metrics']['persistent_extra_device_bytes']['value']==0
    assert f['metrics']['run_gpu_flow']['value'] is None
    failed=sanitize_feedback(r,{'source_sha256':'candidate','status':'failed_review'})
    assert failed['compressed_admission']=='failed_review' and failed['metrics']['run_wall']['value'] is None
    r['diagnostics']['release_completed']=False
    assert sanitize_feedback(r,{'source_sha256':'candidate','status':'passed_review'})['metrics']['run_wall']['value'] is None


@pytest.mark.parametrize('fault',['repeated_order','missing_ptx','wrong_hash','runtime_recompile'])
def test_three_way_summary_requires_backend_and_all_permutation_evidence(tmp_path,fault):
    tri_study(tmp_path)
    if fault=='repeated_order':
        for path in (tmp_path/'jobs').glob('*/result.json'):
            r=json.loads(path.read_text());r['study']['order']=config()['candidates'];path.write_text(json.dumps(r))
    else:
        path=tmp_path/'jobs/triton_w4-0-latency/result.json';r=json.loads(path.read_text())
        if fault=='missing_ptx':(path.parent/'synthetic.ptx').unlink()
        elif fault=='wrong_hash':(path.parent/'synthetic.ptx').write_text('tampered')
        else:r['diagnostics']['candidate_telemetry']['last_gemm']['prepare_kernel_match']=False;path.write_text(json.dumps(r))
    summary=summarize(tmp_path)
    assert not summary['execution_complete'] and not summary['comparisons'][0]['complete']


@pytest.mark.parametrize('value',[float('inf'),-1,None])
def test_invalid_feedback_metric_remains_missing(value):
    r=feedback_record();r['metrics']['run_wall']['value']=value
    assert sanitize_feedback(r,{'source_sha256':'candidate','status':'passed_review'})['metrics']['run_wall']['value'] is None


def test_budget_failures_count_unknown_usage_blocks_and_final_reserve():
    assert not budget_check([{'status':'failed','gpu_worker_wall_seconds':0}]*8,10)['allowed']
    assert not budget_check([{'status':'failed','gpu_worker_wall_seconds':None}],10)['allowed']
    assert not budget_check([{'status':'running','gpu_worker_wall_seconds':0}],10)['allowed']
    attempts=[{'status':'failed','gpu_worker_wall_seconds':470}]
    assert budget_check(attempts,10)['max_worker_seconds']==10
    assert budget_check(attempts,10,final=True)['max_worker_seconds']==120


def test_isolation_receipt_is_not_silently_approved():
    assert not launch_readiness({})['ready']
    keys=json.loads((ROOT/'pilot/protocol.json').read_text())['readiness_requires']
    assert not launch_readiness(dict.fromkeys(keys,True))['ready']
    assert launch_readiness(dict.fromkeys(keys,True),'explicit-model','pinned-version')['ready']


def test_new_cases_all_match_independent_oracle_without_modifying_old_fixtures():
    cases=correctness_cases()
    assert any(f.weight.k==384 for f in cases)
    assert any(f.name=='m5-fp16-subnormal' for f in cases)
    for f in cases:verified_expectations(f)


def test_controller_default_never_executes_gpu_or_creates_output(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'tools/milestone5_controller.py'),'--phase','correctness','--output',str(tmp_path/'no-output')],
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,check=True)
    assert 'Prepared only' in result.stdout and not (tmp_path/'no-output').exists()


def test_alignment_observer_checks_main_before_diagnostic_can_overwrite_it(tmp_path):
    from c1c2_prototype.fixtures import group_witness
    from c1c2_prototype import reference
    spec=importlib.util.spec_from_file_location('alignment_check',ROOT/'tools/milestone5_alignment_check.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    f=group_witness()
    def offset(a):
        t=torch.tensor(a);base=torch.empty(t.numel()+1,dtype=t.dtype)
        r=base[1:].reshape(t.shape);r.copy_(t);return r
    ctx={k:offset(v) for k,v in f.weight.arrays().items()}
    a=offset(f.calls[0]['A']);sa=offset(f.calls[0]['sA'])
    y=offset(reference.evaluate('C1',f.weight,f.calls[0]));checks=[];called=[]
    original=lambda *args:called.append(True)
    module.observe_main(None,ctx,a,sa,y,tmp_path,checks,original)
    assert len(checks)==1 and called==[True]
    y.fill_(999)
    with pytest.raises(AssertionError,match='BEFORE diagnostic D'):
        module.observe_main(None,ctx,a,sa,y,tmp_path,checks,original)
    assert len(checks)==1 and called==[True]


def test_alignment_tool_default_does_not_execute_gpu(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'tools/milestone5_alignment_check.py')],
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,check=True)
    assert 'no GPU execution' in result.stdout
