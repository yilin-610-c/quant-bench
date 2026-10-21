"""Explicit local proxy and redacted diagnostics; all HTTP is synthetic."""
import json
import os
from pathlib import Path
import subprocess
import pytest
from .test_luna_smoke import gateway_module,config,approval,REAL
from c1c2_prototype import api_gateway as parent
from c1c2_prototype import api_gateway_bootstrap as bootstrap


@pytest.mark.parametrize('value',[None,True,'http://remote.invalid:7897','https://127.0.0.1:7897',
    'http://name:secret@127.0.0.1:7897','http://127.0.0.1','http://127.0.0.1:0',
    'http://127.0.0.1:65536','http://127.0.0.1:7897/','http://127.0.0.1:7897?x=1',
    'http://127.0.0.1:7897#x',' http://127.0.0.1:7897'])
def test_proxy_rejects_ambiguous_external_or_credentialed_routes(value):
    c=config();c['transport_proxy_url']=value
    with pytest.raises(bootstrap.GatewayError,match='invalid_explicit_proxy'):
        bootstrap.safe_config(c)


def test_transport_route_is_part_of_approval_identity(tmp_path):
    a,ledger=approval(tmp_path);c=config();c['transport_proxy_url']='http://127.0.0.1:7897'
    bootstrap.safe_config(c)
    assert parent.smoke_scope(c)!=a['scope']
    with pytest.raises(ValueError,match='separate model'):
        parent.live_gate(c,a,execute=True,credential_fd=99,ledger=ledger,output=tmp_path/'new')


@pytest.mark.parametrize('proxy',[None,'http://127.0.0.1:7897'])
@pytest.mark.parametrize('outcome',['ok','401','connect','read','write','pool'])
def test_actual_sdk_explicit_transport_and_sanitized_error_details(gateway_module,monkeypatch,proxy,outcome):
    import httpx
    seen=[];requests=[]
    c=config()
    if proxy is not None:c['transport_proxy_url']=proxy
    monkeypatch.setenv('HTTPS_PROXY','http://unapproved.invalid:99')
    def handle(request):
        requests.append(json.loads(request.content))
        if outcome in ('connect','read','write','pool'):
            cls={'connect':httpx.ConnectTimeout,'read':httpx.ReadTimeout,
                'write':httpx.WriteTimeout,'pool':httpx.PoolTimeout}[outcome]
            raise cls(bootstrap.SYNTHETIC,request=request)
        if outcome=='401':return httpx.Response(401,json={'error':{'message':bootstrap.SYNTHETIC}})
        return httpx.Response(200,json={'id':'synthetic-id','object':'chat.completion','created':0,
            'model':'gpt-6-luna','choices':[{'index':0,'message':{'role':'assistant','content':'ok'},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':8,'completion_tokens':4,'total_tokens':12}})
    def transport(**kwargs):
        seen.append(kwargs);return httpx.MockTransport(handle)
    monkeypatch.setattr(httpx,'HTTPTransport',transport)
    g=bootstrap.Gateway(c,mode='live',secret=bootstrap.SYNTHETIC)
    try:
        if outcome=='ok':assert g.query(parent.SMOKE_MESSAGES)['content']=='ok'
        else:
            with pytest.raises(bootstrap.GatewayError) as caught:g.query(parent.SMOKE_MESSAGES)
            assert caught.value.diagnostics==({'http_status':401} if outcome=='401' else {'timeout_phase':outcome})
            assert bootstrap.SYNTHETIC not in json.dumps(caught.value.diagnostics)
        assert seen==[{'retries':0,'trust_env':False,'proxy':proxy}]
        assert len(requests)==g.sent==1 and g.client.max_retries==0
        bootstrap.validate_luna_payload(c,requests[0])
        with pytest.raises(bootstrap.GatewayError,match='budget'):g.query(parent.SMOKE_MESSAGES)
        assert len(requests)==1
    finally:g.close()


def test_parent_discards_non_allowlisted_error_data(tmp_path):
    class Worker:
        def send(self,message):pass
        def receive(self,token):return {'status':'error','category':'api_timeout','http_requests':1,
            'diagnostics':{'timeout_phase':'read','http_status':401,'exception':'SECRET','headers':'SECRET'}}
    client=object.__new__(parent.GatewayClient)
    client.output=tmp_path;client.worker=Worker();client.token='synthetic';client.mode='live';client.responses=[]
    with pytest.raises(RuntimeError):client.query(parent.SMOKE_MESSAGES)
    saved=(tmp_path/'responses.json').read_text()
    assert 'SECRET' not in saved
    assert client.responses[0]['diagnostics']=={'timeout_phase':'read','http_status':401}


def test_mock_mode_never_constructs_live_proxy_transport(gateway_module,monkeypatch):
    import httpx
    c=config();c['transport_proxy_url']='http://127.0.0.1:7897'
    monkeypatch.setattr(httpx,'HTTPTransport',lambda **kw:pytest.fail('Mock must not connect even to proxy'))
    g=bootstrap.Gateway(c,mode='mock_http',secret=bootstrap.SYNTHETIC,script=['ok'])
    try:assert g.query(parent.SMOKE_MESSAGES)['content']=='ok'
    finally:g.close()


@REAL
@pytest.mark.parametrize('scenario',['normal','http_error','timeout'])
def test_explicit_proxy_config_in_real_network_disabled_namespace(tmp_path,scenario):
    runtime=Path(os.environ['M9_GATEWAY_RUNTIME'])
    base=subprocess.check_output([str(runtime/'bin/python'),'-I','-c','import sys;print(sys.base_prefix)'],
        text=True,env={'PATH':os.defpath}).strip()
    c=config();c['transport_proxy_url']='http://127.0.0.1:7897'
    rfd,wfd=os.pipe();os.write(wfd,bootstrap.SYNTHETIC.encode());os.close(wfd)
    g=None
    try:
        g=parent.GatewayClient(runtime,base,c,tmp_path/'gateway',scenario=scenario,script=['ok'],
            credential_fd=rfd,synthetic_fd_test=True)
        assert not g.ready['credential_environment_present']
        if scenario=='normal':
            result=g.query(parent.SMOKE_MESSAGES)
            assert result['http_requests']==1 and result['real_network_requests']==0
        else:
            with pytest.raises(RuntimeError):g.query(parent.SMOKE_MESSAGES)
            assert g.responses[-1]['diagnostics']==({'http_status':401} if scenario=='http_error' else {'timeout_phase':'read'})
        assert '--share-net' not in g.worker.process.args
    finally:
        if g:assert parent.gateway_exit_valid(g.close())
        os.close(rfd)
    for file in (tmp_path/'gateway').rglob('*'):
        if file.is_file():assert bootstrap.SYNTHETIC.encode() not in file.read_bytes()
