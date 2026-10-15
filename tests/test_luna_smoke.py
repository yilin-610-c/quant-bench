"""M9 preparation only: pinned SDK, synthetic credential and in-memory HTTP.

No test invokes a live Gateway. Approval objects below are CPU-only fixtures,
not authorization for this experiment. Opt-in namespace tests remain offline.
"""
import copy
from datetime import datetime,timezone,timedelta
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from c1c2_prototype import api_gateway as parent
from c1c2_prototype import api_gateway_bootstrap as bootstrap
from c1c2_prototype.spec import ROOT,digest_bytes


def config():return json.loads((ROOT/'configs/api_smoke_m9.json').read_text())


@pytest.fixture
def gateway_module(monkeypatch):
    pytest.importorskip('openai');pytest.importorskip('httpx')
    monkeypatch.syspath_prepend(str(ROOT/'third_party/meta_kernelagent'))
    disabled=logging.root.manager.disable
    yield bootstrap
    logging.disable(disabled)


def test_luna_sdk_serializes_exact_wire_body_and_response(gateway_module,monkeypatch,tmp_path):
    import httpx,importlib.metadata
    assert importlib.metadata.version('openai')=='2.53.0'
    assert importlib.metadata.version('httpx')=='0.28.1'
    monkeypatch.setattr(httpx.HTTPTransport,'handle_request',lambda *a:pytest.fail('network forbidden'))
    g=bootstrap.Gateway(config(),mode='mock_http',secret=bootstrap.SYNTHETIC,script=['Acknowledged.'])
    try:
        r=g.query(parent.SMOKE_MESSAGES)
        body=g.request_records[0]
        assert body=={'model':'gpt-6-luna','messages':parent.SMOKE_MESSAGES,
            'reasoning_effort':'none','max_completion_tokens':256,'service_tier':'default'}
        assert g.client.max_retries==0 and g.sent==1
        assert r['serialized_body_sha256']==g.wire_body_hashes[0]
        assert r['observed_response']['response_model']=='gpt-6-luna'
        assert r['observed_response']['finish_reason']=='stop'
        assert r['observed_response']['system_fingerprint']=='synthetic-fingerprint'
        assert r['observed_response']['service_tier']=='default'
        assert r['usage']=={'prompt_tokens':8,'completion_tokens':4,'total_tokens':12}
        assert r['usage_details']['completion_tokens_details']['reasoning_tokens']==0
        assert r['cost']=={'status':'not_measured','value':None,'reason':'no trusted billing data'}
        assert r['real_network_requests']==0
        (tmp_path/'sdk_wire_evidence.json').write_text(json.dumps({'synthetic':True,'body':body,'response':r},indent=2))
        with pytest.raises(bootstrap.GatewayError):g.query(parent.SMOKE_MESSAGES)
        assert g.sent==1
    finally:g.close()


@pytest.mark.parametrize('scenario,category',[
 ('http_error','api_http_error'),('rate_limit','api_rate_limit'),('timeout','api_timeout'),
 ('truncated_completion','incomplete_response'),('truncated_http','api_response_error'),
 ('credential_echo','credential_in_response'),('encoded_echo','credential_in_response')])
def test_luna_negative_sdk_paths_no_retry_or_fallback(gateway_module,scenario,category):
    g=bootstrap.Gateway(config(),mode='mock_http',secret=bootstrap.SYNTHETIC,script=['ok'],scenario=scenario)
    try:
        with pytest.raises(bootstrap.GatewayError) as e:g.query(parent.SMOKE_MESSAGES)
        assert e.value.category==category and g.sent==1 and bootstrap.SYNTHETIC not in str(e.value)
        with pytest.raises(bootstrap.GatewayError,match='budget'):g.query(parent.SMOKE_MESSAGES)
        assert g.sent==1
    finally:g.close()


def test_luna_missing_usage_is_observed_as_unknown_not_zero(gateway_module):
    g=bootstrap.Gateway(config(),mode='mock_http',secret=bootstrap.SYNTHETIC,script=['ok'],scenario='no_usage')
    try:
        r=g.query(parent.SMOKE_MESSAGES)
        assert r['usage'] is None and r['usage_details'] is None and r['usage_status']=='not_measured'
        assert r['cost']['value'] is None
    finally:g.close()


@pytest.mark.parametrize('key,value',[
 ('base_url','https://other.invalid/v1'),('max_requests',2),('max_output_tokens',257),
 ('sampling',{'reasoning_effort':'none','temperature':1}),('service_tier','auto'),
 ('max_total_cost_usd','11'),('pricing',{})])
def test_luna_fixed_scope_changes_rejected_before_http(key,value):
    c=config();c[key]=value
    with pytest.raises(bootstrap.GatewayError):bootstrap.safe_config(c)


def test_none_effort_is_model_scoped_and_payload_guard_is_independent():
    c=config();bootstrap.safe_config(c)
    c.pop('request_profile');c['model_id']='unreviewed-model'
    with pytest.raises(bootstrap.GatewayError):bootstrap.safe_config(c)
    body={'model':'gpt-6-luna','messages':parent.SMOKE_MESSAGES,'max_completion_tokens':256,
        'reasoning_effort':'none','service_tier':'default'}
    bootstrap.validate_luna_payload(config(),body)
    for changed in [body|{'max_tokens':256},body|{'tools':[]},body|{'messages':[{'role':'user','content':'changed'}]}]:
        with pytest.raises(bootstrap.GatewayError):bootstrap.validate_luna_payload(config(),changed)


def approval(tmp_path):
    c=config();ledger=tmp_path/'synthetic-ledger.json';e=tmp_path/'UNIT_ONLY_quote.txt'
    e.write_text('UNIT TEST ONLY: synthetic approval; not real permission')
    return {'scope':parent.smoke_scope(c),'approval_id':'UNIT_ONLY_NOT_REAL',
      'explicit_authorization_note':'UNIT ONLY; no API authorization',
      'valid_until_utc':(datetime.now(timezone.utc)+timedelta(minutes=10)).isoformat(),
      'ledger_sha256':digest_bytes(str(ledger.resolve()).encode()),
      'official_pricing_rechecked_at_utc':datetime.now(timezone.utc).isoformat(),
      'account_checks':dict.fromkeys(['balance_reviewed','model_access_reviewed','spend_controls_reviewed',
        'standard_global_text_confirmed','pricing_unchanged_confirmed'],True),
      'cost_bound':bootstrap.luna_preflight(c)|{'evidence':[{'path':str(e),'sha256':digest_bytes(e.read_bytes())}]}},ledger


def test_offline_cost_bound_and_live_prerequisites(tmp_path):
    assert bootstrap.luna_preflight(config())['maximum_request_cost_usd']=='0.472692'
    a,ledger=approval(tmp_path)
    def check(a):return parent.live_gate(config(),a,execute=True,credential_fd=99,ledger=ledger,output=tmp_path/'new')
    assert check(a)['api_executed'] is False  # Only validation, no process/FD access.
    for key,value in [('maximum_request_cost_usd','0.000001'),('maximum_request_cost_usd','11')]:
        bad=copy.deepcopy(a);bad['cost_bound'][key]=value
        with pytest.raises(ValueError):check(bad)
    for age in [timedelta(hours=2),timedelta(minutes=-1)]:
        bad=copy.deepcopy(a);bad['official_pricing_rechecked_at_utc']=(datetime.now(timezone.utc)-age).isoformat()
        with pytest.raises(ValueError):check(bad)
    bad=copy.deepcopy(a);bad['account_checks']['pricing_unchanged_confirmed']=False
    with pytest.raises(ValueError):check(bad)
    with pytest.raises(ValueError):check({})
    other=tmp_path/'other-ledger'
    with pytest.raises(ValueError):parent.live_gate(config(),a,execute=True,credential_fd=99,ledger=other,output=tmp_path/'new')


@pytest.mark.parametrize('outcome',['startup_error','missing_usage','clean'])
def test_reservation_precedes_startup_and_is_never_reused(tmp_path,monkeypatch,outcome):
    a,ledger=approval(tmp_path);cf=tmp_path/'c.json';cf.write_text(json.dumps(config()));af=tmp_path/'a.json';af.write_text(json.dumps(a))
    class Fake:
        def __init__(self,*args,**kwargs):
            data=json.loads(ledger.read_text());assert data['api_requests'][0]['status']=='reserved'
            assert data['api_requests'][0]['pre_send_cost_bound']['maximum_request_cost_usd']=='0.472692'
            assert (tmp_path/'result/pre_send.json').exists()
            if outcome=='startup_error':raise RuntimeError('CPU SIMULATION ONLY')
        def query(self,messages):return {'usage':None if outcome=='missing_usage' else {'total_tokens':12},
            'cost':{'status':'not_measured','value':None}}
        def close(self):return {'returncode':0,'timeout':False,'live_observed_descendants_after_cleanup':[],
            'output_pipe_closed':True,'unexpected_trailing_data':False}
    monkeypatch.setattr(parent,'GatewayClient',Fake)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**kw:'unused runtime')
    opt=SimpleNamespace(execute_real_api=True,config=cf,approval=af,ledger=ledger,output=tmp_path/'result',
        credential_fd=99,gateway_runtime=tmp_path/'no-runtime')
    if outcome=='startup_error':
        with pytest.raises(RuntimeError):parent.smoke(opt)
    else:
        r=parent.smoke(opt);assert r['status']==('pass' if outcome=='clean' else 'incomplete_usage')
    assert json.loads(ledger.read_text())['api_requests'][0]['status']==('settled' if outcome=='clean' else 'reserved')
    opt.output=tmp_path/'another-output'
    with pytest.raises(ValueError,match='already consumed'):parent.smoke(opt)
    (tmp_path/'SIMULATION_ONLY.json').write_text('{"actual_api_requests":0}')


def test_default_and_offline_preflight_never_read_keys_or_start_process(monkeypatch):
    from c1c2_prototype.luna_preflight import prepare
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**kw:pytest.fail('no child/network'))
    monkeypatch.setattr(os,'getenv',lambda *a:pytest.fail('no ambient keys'))
    r=prepare(config());assert r['AUTHORIZED'] is False and r['EXECUTED'] is False and r['real_api_requests']==0
    assert parent.smoke(SimpleNamespace(execute_real_api=False))['api_executed'] is False


def test_live_only_dns_mount_does_not_expose_parent_etc_or_enable_mock_network(monkeypatch):
    # Command construction is a unit test, not a namespace execution claim.
    monkeypatch.setattr(parent.shutil,'which',lambda name:None)
    with pytest.raises(parent.IsolationUnavailable):
        parent.gateway_command(ROOT/'.venv-m8',sys.base_prefix,mode='mock_http')
    monkeypatch.setattr(parent.shutil,'which',lambda name:'/usr/bin/'+name)
    live=parent.gateway_command(ROOT/'.venv-m8',sys.base_prefix,mode='live',credential_fd=99)
    mock=parent.gateway_command(ROOT/'.venv-m8',sys.base_prefix,mode='mock_http')
    assert '--share-net' in live and '--share-net' not in mock
    assert '/etc/resolv.conf' in live and '/etc/resolv.conf' not in mock
    assert '/etc' not in live[live.index('--ro-bind')+1:live.index('--ro-bind')+3]


REAL=pytest.mark.skipif(os.environ.get('M9_REAL_ISOLATION')!='1',reason='opt-in offline M9 namespace requires existing runtime')


@REAL
@pytest.mark.parametrize('scenario',['normal','http_error','rate_limit','timeout','truncated_completion','no_usage'])
def test_actual_luna_namespace_synthetic_fd_sdk_and_logs(tmp_path,scenario):
    runtime=Path(os.environ['M9_GATEWAY_RUNTIME'])
    base=subprocess.check_output([str(runtime/'bin/python'),'-I','-c','import sys;print(sys.base_prefix)'],
        text=True,env={'PATH':os.defpath}).strip()
    read_fd,write_fd=os.pipe();os.write(write_fd,bootstrap.SYNTHETIC.encode());os.close(write_fd)
    g=None
    try:
        g=parent.GatewayClient(runtime,base,config(),tmp_path/'gateway',scenario=scenario,script=['Acknowledged.'],
            credential_fd=read_fd,synthetic_fd_test=True)
        assert not g.ready['credential_environment_present']
        if scenario not in ('normal','no_usage'):
            with pytest.raises(RuntimeError):g.query(parent.SMOKE_MESSAGES)
            assert g.responses[-1]['http_requests']==1
        else:
            r=g.query(parent.SMOKE_MESSAGES)
            assert r['real_network_requests']==0 and r['http_requests']==1
            assert r['request_parameters']=={'model':'gpt-6-luna','reasoning_effort':'none',
                'max_completion_tokens':256,'service_tier':'default'}
            if scenario=='no_usage':assert r['usage'] is None
    finally:
        if g:assert parent.gateway_exit_valid(g.close())
        os.close(read_fd)
    for f in (tmp_path/'gateway').rglob('*'):
        if f.is_file():assert bootstrap.SYNTHETIC.encode() not in f.read_bytes()
