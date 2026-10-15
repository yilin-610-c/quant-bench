"""M8 CPU/HTTP-transport fakes; real namespace cases have an explicit opt-in."""
import base64
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from c1c2_prototype import api_gateway as parent
from c1c2_prototype import meta_integration as meta
from c1c2_prototype.spec import ROOT,digest_json,digest_bytes


def config():
    return {'provider':'openai_compatible','model_id':'synthetic-model','model_version':'synthetic-v1',
        'base_url':'https://provider.invalid/v1','sampling':{'temperature':.3},'max_output_tokens':128,
        'max_response_bytes':8192,'max_requests':1,'request_timeout_seconds':2,'max_total_cost_usd':'0.01'}


@pytest.fixture
def gateway_module(monkeypatch):
    pytest.importorskip('openai');pytest.importorskip('httpx')
    monkeypatch.syspath_prepend(str(meta.UPSTREAM))
    from c1c2_prototype import api_gateway_bootstrap as m
    import logging
    disabled=logging.root.manager.disable
    yield m
    logging.disable(disabled)


def test_public_helper_import_does_not_change_parent_runtime_identity():
    before=list(sys.path)
    from c1c2_prototype.meta_agent_bootstrap import mock_source
    assert sys.path==before and 'Candidate' in mock_source('C2','correct')


def test_visible_c2_accepts_quantization_rejects_fp16_bypass(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'pilot'))
    from c1c2_prototype.meta_agent_bootstrap import mock_source
    path=ROOT/'pilot/visible_c2_m8.py';spec=importlib.util.spec_from_file_location('visible_c2',path)
    visible=importlib.util.module_from_spec(spec);spec.loader.exec_module(visible)
    good={};exec(mock_source('C2','correct'),good);visible.check(good['Candidate'])
    bad={};exec(mock_source('C2','numerical'),bad)
    with pytest.raises(AssertionError):visible.check(bad['Candidate'])


def test_c2_hidden_sequence_independent_and_oracle_quantization_sensitive():
    from c1c2_prototype.runner import verified_expectations
    from c1c2_prototype.fixtures import a8_witness
    f=meta.integration_fixture('C2');public=a8_witness()
    assert f.weight.n==3 and f.weight.k==256 and len(f.calls)==3
    assert f.calls[0]['X'].shape!=public.calls[0]['X'].shape
    target=verified_expectations(f)
    assert (target[0]==target[2]).all() and not (target[0]==target[1]).all()


def test_pinned_meta_provider_actual_sdk_formats_and_parses(gateway_module,monkeypatch):
    m=gateway_module
    import httpx
    monkeypatch.setattr(httpx.HTTPTransport,'handle_request',lambda *a:pytest.fail('real network forbidden'))
    g=m.Gateway(config(),mode='mock_http',secret=m.SYNTHETIC,script=['synthetic response'])
    try:
        result=g.query([{'role':'user','content':'public task'}])
        assert g.provider.get_response.__func__.__module__=='utils.providers.openai_base'
        assert g.client.max_retries==0 and g.sent==1
        request=g.request_records[0]
        assert request['messages']==[{'role':'user','content':'public task'}]
        assert request['model']=='synthetic-model' and request['max_tokens']==128 and request['temperature']==.3
        assert result['content']=='synthetic response' and result['observed_response']['response_model']=='synthetic-model'
        assert result['usage_status']=='synthetic' and result['usage']['total_tokens']==12
        assert result['cost']['value'] is None and m.SYNTHETIC not in json.dumps(result)
        with pytest.raises(m.GatewayError,match='budget'):g.query([{'role':'user','content':'again'}])
        assert g.sent==1
    finally:g.close()


@pytest.mark.parametrize('scenario,category',[
    ('timeout','api_timeout'),('http_error','api_http_error'),('redirect','api_http_error'),
    ('malformed','api_response_error'),('credential_echo','credential_in_response'),('encoded_echo','credential_in_response')])
def test_sdk_errors_are_fixed_categories_no_retry_key_or_fallback(gateway_module,scenario,category):
    m=gateway_module;g=m.Gateway(config(),mode='mock_http',secret=m.SYNTHETIC,script=['x'],scenario=scenario)
    try:
        with pytest.raises(m.GatewayError) as caught:g.query([{'role':'user','content':'allowed public prompt'}])
        assert caught.value.category==category and m.SYNTHETIC not in str(caught.value)
        assert g.sent==1
    finally:g.close()


def test_missing_usage_and_billing_remain_not_measured(gateway_module):
    m=gateway_module;g=m.Gateway(config(),mode='mock_http',secret=m.SYNTHETIC,script=['x'],scenario='no_usage')
    try:
        r=g.query([{'role':'user','content':'public'}])
        assert r['usage'] is None and r['usage_status']=='not_measured' and r['cost']['value'] is None
    finally:g.close()


@pytest.mark.parametrize('part',['prompt','model','encoded_prompt'])
def test_credential_content_rejected_before_transport(gateway_module,part):
    m=gateway_module;c=config()
    if part=='model':
        c['model_id']=m.SYNTHETIC
        with pytest.raises(m.GatewayError,match='config'):m.Gateway(c,mode='mock_http',secret=m.SYNTHETIC)
        return
    g=m.Gateway(c,mode='mock_http',secret=m.SYNTHETIC,script=['x'])
    try:
        content=m.SYNTHETIC if part=='prompt' else base64.b64encode(m.SYNTHETIC.encode()).decode()
        with pytest.raises(m.GatewayError,match='disallowed'):g.query([{'role':'user','content':content}])
        assert g.sent==0
    finally:g.close()


def test_parent_only_authorizes_exact_public_source_and_sanitized_history():
    public='PUBLIC C2 SPEC';visible='VISIBLE WITNESS';records=[{'source':'class Candidate: pass',
        'feedback':{'failure_category':'incorrect_numerical','max_ulps':3}}]
    expected=parent.expected_messages(public,visible,records)
    assert public in expected[0]['content'] and 'PREVIOUS ATTEMPTS' in expected[0]['content']
    msg={'kind':'model_request','model':'m','messages':expected}
    assert parent.authorize_messages(msg,'m',expected)==expected
    forged=copy.deepcopy(msg);forged['messages'][0]['content']+=' hidden fixture / raw evaluator logs'
    with pytest.raises(ValueError):parent.authorize_messages(forged,'m',expected)
    forged=copy.deepcopy(msg);forged['base_url']='https://elsewhere.invalid'
    with pytest.raises(ValueError):parent.authorize_messages(forged,'m',expected)


def test_default_api_cli_does_not_open_key_sdk_or_network(monkeypatch):
    monkeypatch.setattr(Path,'read_text',lambda *a,**k:pytest.fail('no config/key reads in default mode'))
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:pytest.fail('no process/network default'))
    monkeypatch.setattr(sys,'argv',['api_gateway'])
    assert parent.main()==0
    assert parent.smoke(SimpleNamespace(execute_real_api=False))['api_executed'] is False


def unit_approval(tmp_path,c):
    evidence=tmp_path/'synthetic-cost-bound';evidence.write_text('UNIT ONLY: no real authorization or billing guarantee')
    ledger=tmp_path/'api-ledger'
    approval={'scope':parent.smoke_scope(c),'approval_id':'synthetic-unit-only',
        'explicit_authorization_note':'UNIT ONLY, not permission for real API',
        'valid_until_utc':'2099-01-01T00:00:00+00:00',
        'ledger_sha256':digest_bytes(str(ledger.resolve()).encode()),
        'cost_bound':{'maximum_request_cost_usd':'0.005','basis':'synthetic unit evidence',
            'evidence':[{'path':str(evidence),'sha256':digest_bytes(evidence.read_bytes())}]}}
    return approval,ledger


def test_real_smoke_gate_requires_bound_model_ledger_cost_and_credential_method(tmp_path):
    c=config();approval,ledger=unit_approval(tmp_path,c)
    assert parent.live_gate(c,approval,execute=True,credential_fd=99,ledger=ledger,output=tmp_path/'new')['status']=='separately_authorized'
    # This tests validation only; no descriptor is read and no process starts.
    with pytest.raises(ValueError):parent.live_gate(c,{},execute=True,credential_fd=99,ledger=ledger,output=tmp_path/'new')
    with pytest.raises(ValueError):parent.live_gate(c,approval,execute=True,credential_fd=None,ledger=ledger,output=tmp_path/'new')
    with pytest.raises(ValueError):parent.live_gate(c,approval,execute=True,credential_fd=99,ledger=tmp_path/'other',output=tmp_path/'new')
    changed=copy.deepcopy(c);changed['model_id']='different'
    with pytest.raises(ValueError):parent.live_gate(changed,approval,execute=True,credential_fd=99,ledger=ledger,output=tmp_path/'new')
    approval['cost_bound']['maximum_request_cost_usd']='1'
    with pytest.raises(ValueError):parent.live_gate(c,approval,execute=True,credential_fd=99,ledger=ledger,output=tmp_path/'new')


def test_unknown_api_startup_usage_is_reserved_and_cannot_replay_approval(tmp_path,monkeypatch):
    c=config();approval,ledger=unit_approval(tmp_path,c)
    cf=tmp_path/'config.json';cf.write_text(json.dumps(c));af=tmp_path/'approval.json';af.write_text(json.dumps(approval))
    class NoRequest:
        def __init__(self,*a,**kw):raise RuntimeError('CPU simulation: no SDK/no request')
    monkeypatch.setattr(parent,'GatewayClient',NoRequest)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**kw:'synthetic runtime')
    a=SimpleNamespace(execute_real_api=True,config=cf,approval=af,ledger=ledger,credential_fd=99,
        gateway_runtime=tmp_path/'unused-runtime',output=tmp_path/'attempt')
    with pytest.raises(RuntimeError):parent.smoke(a)
    assert json.loads(ledger.read_text())['api_requests'][0]['status']=='reserved'
    a.output=tmp_path/'second'
    with pytest.raises(ValueError,match='already consumed'):parent.smoke(a)
    (tmp_path/'CPU_SIMULATION_NOT_REAL_API.json').write_text(json.dumps({'api_executed':False}))


def test_missing_or_failed_gateway_exit_cannot_be_complete_success():
    clean={'returncode':0,'timeout':False,'live_observed_descendants_after_cleanup':[],
        'output_pipe_closed':True,'unexpected_trailing_data':False}
    assert parent.gateway_exit_valid(clean)
    for key,value in [('returncode',1),('timeout',True),('output_pipe_closed',False),
                      ('live_observed_descendants_after_cleanup',[12345678]),('unexpected_trailing_data',True)]:
        assert not parent.gateway_exit_valid(clean|{key:value})
    assert not parent.gateway_exit_valid(None) and not parent.gateway_exit_valid({})


def test_gpu_resource_query_timeout_preserves_raw_attempt_not_zero(tmp_path,monkeypatch):
    from c1c2_prototype import gpu_agent
    def timeout(*args,**kwargs):raise subprocess.TimeoutExpired('synthetic query',10)
    monkeypatch.setattr(subprocess,'run',timeout)
    out=tmp_path/'CPU_MOCK_query.json'
    with pytest.raises(subprocess.TimeoutExpired):gpu_agent.resource_snapshot('synthetic-device',out)
    record=json.loads(out.read_text())
    assert record['records'][0]['returncode'] is None and record['records'][0]['stdout'] is None


@pytest.mark.parametrize('scheme',['http://provider.invalid/v1','https://user:pass@provider.invalid/v1','https://provider.invalid/v1?secret=x'])
def test_unapproved_endpoint_forms_rejected_without_network(gateway_module,scheme):
    c=config();c['base_url']=scheme
    with pytest.raises(gateway_module.GatewayError):gateway_module.safe_config(c)


@pytest.mark.parametrize('failure',['resource_timeout','close_unknown','descendant'])
def test_cpu_mock_gpu_review_failures_do_not_become_success_or_clear_budget(tmp_path,monkeypatch,failure):
    """Parent-only simulation, not evidence of H100 execution or cleanup."""
    import numpy as np
    from c1c2_prototype import gpu_agent,isolation
    from c1c2_prototype.fixtures import group_witness
    from c1c2_prototype.submission import snapshot
    source=tmp_path/'source';source.mkdir();(source/'entry.py').write_text('class Candidate:pass')
    manifest=snapshot(source,tmp_path/'snapshot','entry:Candidate')
    devices={'device_node':'/dev/nvidia0'};device_file=tmp_path/'devices';device_file.write_text(json.dumps(devices))
    receipt=tmp_path/'receipt';receipt.write_text(json.dumps({'device_manifest_sha256':digest_json(devices)}))
    a=SimpleNamespace(execute_gpu=True,gpu_uuid='GPU-'+'00000000-0000-0000-0000-000000000000',
        output=tmp_path/'evaluation',ledger=tmp_path/'ledger',receipt=receipt,device_manifest=device_file,
        profile=ROOT/'configs/h100_agent_smoke_m7.json',attempt='cpu-simulation',allocation_note='CPU MOCK ONLY')
    monkeypatch.setattr(gpu_agent,'validate_gate',lambda *args:None)
    monkeypatch.setattr(gpu_agent,'namespace_command',lambda m,r,s,p,d,u:[str(d)])
    observations=[]
    def observe(*args):
        observations.append(True)
        if len(observations)==1 and failure=='resource_timeout':raise subprocess.TimeoutExpired('synthetic query',10)
        return {'device_minor':0,'historical_utilization_percent':0}
    monkeypatch.setattr(gpu_agent,'resource_snapshot',observe)
    class Fake:
        def __init__(self,args,*other,**kw):self.data=Path(args[0]);self.process=SimpleNamespace(args=args)
        def send(self,m):
            self.message=m
            if m['kind']=='run':np.array([[3]],np.float32).tofile(self.data/'Y.bin')
        def receive(self,token,status=None):
            return {'status':status or {'prepare':'prepared','run':'output','release':'released'}[self.message['kind']],
                'call_index':self.message.get('call_index')}
        def close(self):
            if failure=='close_unknown':raise RuntimeError('synthetic close failure')
            return {'returncode':0,'timeout':False,'unexpected_trailing_data':False,
                'live_observed_descendants_after_cleanup':[12345678] if failure=='descendant' else [],
                'output_pipe_closed':True,'wall_seconds':.01}
    monkeypatch.setattr(isolation,'Worker',Fake)
    r=gpu_agent.evaluate_gpu(group_witness(),tmp_path/'snapshot',manifest,a)
    assert not r['execution_valid'] and r['failure_category'] is not None
    entry=json.loads(a.ledger.read_text())['attempts'][0]
    assert entry['status']==('settled' if failure=='resource_timeout' else 'reserved')
    assert entry.get('outcome')!='pass'
    (a.output/'CPU_SIMULATION_NOT_GPU.json').write_text(json.dumps({'gpu_executed':False,'scope':'mock parent review regression'}))


REAL=pytest.mark.skipif(os.environ.get('M8_REAL_ISOLATION')!='1',reason='actual M8 namespaces opt-in; not validated by skip')


@REAL
@pytest.mark.parametrize('provider_mode',['mock','mock_http'])
def test_actual_c2_meta_namespace_trace_and_prompt(provider_mode,tmp_path):
    c=json.loads((ROOT/'configs/meta_agent_m8.json').read_text());c['provider']=provider_mode
    path=tmp_path/'config.json';path.write_text(json.dumps(c))
    r=meta.run(tmp_path/'run',Path(os.environ['M8_AGENT_RUNTIME']),config_path=path,
        gateway_runtime=Path(os.environ['M8_GATEWAY_RUNTIME']) if provider_mode=='mock_http' else None)
    assert r['status']=='pass' and r['task']=='C2' and r['required_upstream_calls_observed']
    assert [a['feedback']['failure_category'] for a in r['attempts']]==['build_error','incorrect_numerical',None,None]
    assert r['attempts'][-1]['submission_sha256']==r['attempts'][-2]['submission_sha256']
    assert all(a['feedback']['compressed_admission']=='unknown' for a in r['attempts'])
    for i in (2,3):
        record=json.loads((tmp_path/f'run/evaluation-{i}/result.json').read_text())
        assert len(record['cases'])==3 and record['execution_valid']
    calls=[x for x in r['calls'] if x['event'] in ('GatewayProvider.get_response','MockProvider.get_response')]
    assert len(calls)==3
    for item in calls:
        prompt=item['messages'][0]['content']
        assert 'C2 primary' in prompt and 'per-row' in prompt and 'np.float32(1)' in prompt
        assert 'runtime-sequence' not in prompt
    if provider_mode=='mock_http':
        responses=json.loads((tmp_path/'run/gateway/responses.json').read_text())
        assert [x['http_requests'] for x in responses]==[1,2,3]
        assert all(x['request_scope']=='synthetic_transport' and x['usage_status']=='synthetic' and x['cost']['value'] is None for x in responses)
        assert r['gateway_exit']['returncode']==0 and not r['gateway_exit']['live_observed_descendants_after_cleanup']


@REAL
def test_actual_gateway_synthetic_credential_fd_never_leaks(tmp_path):
    from c1c2_prototype.api_gateway_bootstrap import SYNTHETIC
    runtime=Path(os.environ['M8_GATEWAY_RUNTIME'])
    base=subprocess.check_output([str(runtime/'bin/python'),'-I','-c','import sys;print(sys.base_prefix)'],text=True,env={'PATH':os.defpath}).strip()
    read_fd,write_fd=os.pipe();os.write(write_fd,SYNTHETIC.encode());os.close(write_fd)
    gateway=None
    try:
        gateway=parent.GatewayClient(runtime,base,config(),tmp_path/'gateway',credential_fd=read_fd,
            synthetic_fd_test=True,script=['synthetic-only response'])
        assert not gateway.ready['credential_environment_present']
        response=gateway.query([{'role':'user','content':'public smoke'}]);assert response['content']=='synthetic-only response'
    finally:
        if gateway:assert gateway.close()['returncode']==0
        os.close(read_fd)
    for p in (tmp_path/'gateway').rglob('*'):
        if p.is_file():assert SYNTHETIC.encode() not in p.read_bytes()


@REAL
@pytest.mark.parametrize('scenario',['http_error','credential_echo','timeout'])
def test_actual_gateway_namespace_fail_closed_and_no_credential_logs(tmp_path,scenario):
    from c1c2_prototype.api_gateway_bootstrap import SYNTHETIC
    runtime=Path(os.environ['M8_GATEWAY_RUNTIME'])
    base=subprocess.check_output([str(runtime/'bin/python'),'-I','-c','import sys;print(sys.base_prefix)'],text=True,env={'PATH':os.defpath}).strip()
    gateway=parent.GatewayClient(runtime,base,config(),tmp_path/'gateway',scenario=scenario,script=['x'])
    try:
        with pytest.raises(RuntimeError):gateway.query([{'role':'user','content':'public smoke'}])
    finally:assert gateway.close()['returncode']==0
    for p in (tmp_path/'gateway').rglob('*'):
        if p.is_file():assert SYNTHETIC.encode() not in p.read_bytes()
