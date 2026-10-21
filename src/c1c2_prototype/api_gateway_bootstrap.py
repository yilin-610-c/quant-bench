"""Standalone trusted API process. No evaluator/fixture/research imports.

Mock HTTP uses the actual pinned SDK and Meta provider with MockTransport inside
a network-disabled namespace. Live mode requires parent approval + credential FD
mounted privately as /credential; this process never reads ambient keys.
"""
import base64
import json
import logging
import hashlib
import os
from pathlib import Path
import struct
import sys
from urllib.parse import quote

SYNTHETIC='M8_TEST_ONLY_'+'NOT_A_CREDENTIAL'
LUNA_PROFILE='openai-luna-smoke-m9-v1'
LUNA_SMOKE_TEXT='Reply with a short acknowledgement. This is an explicitly authorized API connectivity smoke, not an Agent capability experiment.'


def luna_preflight(config):
    """Offline quote bound, not authorization or measured billing.

    Use the entire advertised context as an input upper bound (including chat
    framing), avoiding an unverified local tokenizer estimate. Conservatively
    charge both input and cache writes at long-context rates for every token.
    """
    from decimal import Decimal
    fixed={'request_profile':LUNA_PROFILE,'provider':'openai_compatible',
        'model_id':'gpt-6-luna','base_url':'https://api.openai.com/v1',
        'sampling':{'reasoning_effort':'none'},'max_output_tokens':256,
        'max_requests':1,'max_total_cost_usd':'10','service_tier':'default'}
    if any(config.get(k)!=v for k,v in fixed.items()):raise GatewayError('luna_scope_changed')
    pricing={'context_tokens':1050000,'short_input_usd_per_million':'0.10',
        'short_output_usd_per_million':'0.50','long_input_usd_per_million':'0.20',
        'long_cache_write_usd_per_million':'0.25','long_output_usd_per_million':'0.75'}
    if config.get('pricing')!=pricing:raise GatewayError('luna_quote_unconfirmed')
    bound=(Decimal(pricing['context_tokens'])*(Decimal(pricing['long_input_usd_per_million'])+
        Decimal(pricing['long_cache_write_usd_per_million']))+
        Decimal(config['max_output_tokens'])*Decimal(pricing['long_output_usd_per_million']))/Decimal(1000000)
    if not 0<bound<=Decimal(config['max_total_cost_usd']):raise GatewayError('luna_cost_exceeded')
    return {'maximum_request_cost_usd':str(bound),'input_token_upper_bound':pricing['context_tokens'],
        'completion_token_upper_bound_including_reasoning':256,'processing':'standard/global/text',
        'basis':'full context at long input + cache-write rates; output including reasoning at long rate',
        'not_an_exact_prompt_token_count':True,'not_account_hard_cap':True}


def validate_luna_payload(config,payload):
    if config.get('request_profile')!=LUNA_PROFILE:return
    luna_preflight(config)
    expected={'model':'gpt-6-luna','messages':[{'role':'user','content':LUNA_SMOKE_TEXT}],
        'max_completion_tokens':256,'reasoning_effort':'none','service_tier':'default'}
    if payload!=expected:raise GatewayError('luna_serialized_request_changed')



class GatewayError(Exception):
    def __init__(self,category,diagnostics=None):
        self.category=category
        self.diagnostics=diagnostics


def safe_config(value):
    from urllib.parse import urlsplit
    if value.get('provider')!='openai_compatible':raise GatewayError('unsupported_provider')
    if not isinstance(value.get('model_id'),str) or not value['model_id']:raise GatewayError('model_required')
    parsed=urlsplit(value.get('base_url') or '')
    if parsed.scheme!='https' or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise GatewayError('endpoint_required')
    if parsed.path.rstrip('/')!='/v1':raise GatewayError('unsupported_endpoint_path')
    # Explicit, scope-hashed local transport only. Never inherit ambient proxy
    # variables, accept proxy credentials, or change the authorized API origin.
    if 'transport_proxy_url' in value:
        try:
            if not isinstance(value['transport_proxy_url'],str) or any(c.isspace() for c in value['transport_proxy_url']):
                raise ValueError
            proxy=urlsplit(value['transport_proxy_url'])
            if (proxy.scheme!='http' or proxy.hostname not in ('127.0.0.1','::1')
                or proxy.username is not None or proxy.password is not None
                or proxy.path or proxy.query or proxy.fragment
                or proxy.port is None or not 1<=proxy.port<=65535):
                raise ValueError
        except (TypeError,ValueError,AttributeError):
            raise GatewayError('invalid_explicit_proxy') from None
    for key,lo,hi in [('max_output_tokens',1,4096),('max_response_bytes',1,8192),('max_requests',1,7)]:
        if type(value.get(key))!=int or not lo<=value[key]<=hi:raise GatewayError('invalid_limits')
    timeout=value.get('request_timeout_seconds')
    if type(timeout) not in (int,float) or not 0<timeout<=60:raise GatewayError('invalid_timeout')
    sampling=value.get('sampling',{})
    if not isinstance(sampling,dict) or set(sampling)-{'temperature','top_p','reasoning_effort'}:
        raise GatewayError('unsupported_sampling')
    for k in ('temperature','top_p'):
        if k in sampling and (type(sampling[k]) not in (int,float) or not 0<=sampling[k]<=(2 if k=='temperature' else 1)):
            raise GatewayError('invalid_sampling')
    efforts=(('none','low','medium','high','xhigh','max') if value['model_id']=='gpt-6-luna'
        else ('minimal','low','medium','high'))
    if 'reasoning_effort' in sampling and sampling['reasoning_effort'] not in efforts:
        raise GatewayError('invalid_sampling')
    if value.get('request_profile')==LUNA_PROFILE:luna_preflight(value)
    return value


def credential_variants(secret):
    return {secret,base64.b64encode(secret.encode()).decode(),secret.encode().hex(),quote(secret,safe='')}


class Gateway:
    def __init__(self,config,*,mode,secret,script=None,scenario='normal'):
        logging.disable(logging.CRITICAL)  # Only in the isolated API process.
        self.config=safe_config(config);self.mode=mode;self.secret=secret
        if mode not in ('mock_http','live') or not secret or len(secret)>4096 or any(c.isspace() for c in secret):
            raise GatewayError('invalid_credential')
        if any(s in json.dumps(config) for s in credential_variants(secret)):
            raise GatewayError('credential_in_config')
        self.sent=0;self.script=script or [];self.scenario=scenario;self.request_records=[];self.wire_body_hashes=[];self.observed=None
        import httpx
        from openai import OpenAI
        sys.path.insert(0,'/upstream')
        from utils.providers.openai_base import OpenAICompatibleProvider
        owner=self
        self._httpx=httpx
        class Transport(httpx.BaseTransport):
            def __init__(self):
                self.network=(httpx.HTTPTransport(retries=0,trust_env=False,
                    proxy=owner.config.get('transport_proxy_url')) if mode=='live' else None)
            def handle_request(self,request):
                if str(request.url)!=owner.config['base_url'].rstrip('/')+'/chat/completions':
                    raise GatewayError('endpoint_changed')
                if request.method!='POST' or owner.sent>=owner.config['max_requests']:
                    raise GatewayError('request_budget_exhausted')
                payload=json.loads(request.content)
                if any(s in json.dumps(payload) for s in credential_variants(secret)):
                    raise GatewayError('disallowed_content')
                validate_luna_payload(owner.config,payload)
                owner.sent+=1
                # Record payload only; never headers, cookies, URL auth or errors.
                owner.request_records.append(payload)
                owner.wire_body_hashes.append(hashlib.sha256(request.content).hexdigest())
                if mode=='live':return self.network.handle_request(request)
                if scenario=='timeout':raise httpx.ReadTimeout('synthetic timeout',request=request)
                if scenario=='rate_limit':return httpx.Response(429,json={'error':{'message':secret,'type':'synthetic'}})
                if scenario=='truncated_http':return httpx.Response(200,content=b'{"choices":[')
                if scenario=='http_error':return httpx.Response(401,json={'error':{'message':secret,'type':'synthetic'}})
                if scenario=='redirect':return httpx.Response(307,headers={'location':'https://elsewhere.invalid/v1/chat/completions'})
                if scenario=='malformed':return httpx.Response(200,content=b'not JSON')
                if scenario=='credential_echo':content=secret
                elif scenario=='encoded_echo':content=base64.b64encode(secret.encode()).decode()
                else:
                    if owner.sent>len(owner.script):raise GatewayError('script_exhausted')
                    content=owner.script[owner.sent-1]
                body={'id':'synthetic-response-'+str(owner.sent),'object':'chat.completion','created':0,
                    'model':owner.config['model_id'],'choices':[{'index':0,'message':{'role':'assistant','content':content},'finish_reason':'length' if scenario=='truncated_completion' else 'stop'}],
                    'system_fingerprint':'synthetic-fingerprint','service_tier':'default'}
                if scenario!='no_usage':body['usage']={'prompt_tokens':8,'completion_tokens':4,'total_tokens':12,
                    'prompt_tokens_details':{'cached_tokens':0},'completion_tokens_details':{'reasoning_tokens':0}}
                return httpx.Response(200,json=body)
            def close(self):
                if self.network:self.network.close()
        self.client=OpenAI(api_key=secret,organization='',project='',webhook_secret='',admin_api_key='',
            base_url=config['base_url'],max_retries=0,
            timeout=config['request_timeout_seconds'],http_client=httpx.Client(transport=Transport(),
                timeout=config['request_timeout_seconds'],trust_env=False,follow_redirects=False))
        class ExplicitProvider(OpenAICompatibleProvider):
            def __init__(self):self.client=owner.client
            @property
            def name(self):return 'openai_compatible'
            def get_max_tokens_limit(self,model_name):return owner.config['max_output_tokens']
            def _build_api_params(self,model_name,messages,**kwargs):
                params=super()._build_api_params(model_name,messages,**kwargs)
                # Remove upstream's implicit sampling/reasoning defaults. Only
                # values explicitly authorized in this config reach the API.
                params.pop('temperature',None);params.pop('reasoning_effort',None)
                if model_name=='gpt-6-luna':
                    params['max_completion_tokens']=params.pop('max_tokens',owner.config['max_output_tokens'])
                params.update(owner.config.get('sampling',{}))
                if owner.config.get('request_profile')==LUNA_PROFILE:params['service_tier']='default'
                return params
        self.provider=ExplicitProvider()
        # Keep inherited get_response/_build_api_params, but observe actual SDK
        # response identity (upstream LLMResponse.model is the configured alias).
        original=self.client.chat.completions.create
        def observe(*args,**kwargs):
            response=original(*args,**kwargs)
            self.observed={'response_id':response.id,'response_model':response.model,
                'system_fingerprint':getattr(response,'system_fingerprint',None),
                'service_tier':getattr(response,'service_tier',None),'request_id':getattr(response,'_request_id',None),
                'finish_reason':response.choices[0].finish_reason if response.choices else None}
            self.usage_details=response.usage.model_dump() if response.usage is not None else None
            return response
        self.client.chat.completions.create=observe

    def query(self,messages):
        if self.sent>=self.config['max_requests']:raise GatewayError('request_budget_exhausted')
        if (not isinstance(messages,list) or len(messages)!=1 or set(messages[0])!={'role','content'}
            or messages[0]['role']!='user' or not isinstance(messages[0]['content'],str)):
            raise GatewayError('invalid_messages')
        raw=json.dumps(messages,ensure_ascii=False)
        if len(raw.encode())>2**20 or any(s in raw for s in credential_variants(self.secret)):
            raise GatewayError('disallowed_content')
        try:
            response=self.provider.get_response(self.config['model_id'],messages,
                max_tokens=self.config['max_output_tokens'],high_reasoning_effort=False)
            if self.observed['finish_reason']!='stop':raise GatewayError('incomplete_response')
            content=response.content
            if not isinstance(content,str) or len(content.encode())>self.config['max_response_bytes']:
                raise GatewayError('invalid_response')
            usage=response.usage
            if usage is not None:
                usage={k:usage[k] for k in ('prompt_tokens','completion_tokens','total_tokens') if k in usage}
                if any(type(v)!=int or v<0 for v in usage.values()):raise GatewayError('invalid_usage')
                if set(usage)!={'prompt_tokens','completion_tokens','total_tokens'} or usage['total_tokens']!=usage['prompt_tokens']+usage['completion_tokens']:
                    raise GatewayError('invalid_usage')
            result={'content':content,'usage':usage,'usage_details':self.usage_details,'usage_status':'synthetic' if self.mode=='mock_http' and usage is not None else
                ('reported_by_provider' if usage is not None else 'not_measured'),
                'cost':{'status':'not_measured','value':None,'reason':'no trusted billing data'},
                'model_version_configured':self.config.get('model_version'),'observed_response':self.observed,
                'http_requests':self.sent,'request_scope':'synthetic_transport' if self.mode=='mock_http' else 'real_api',
                'http_requests_semantics':'transport dispatch attempts; not billable model completions',
                'real_network_requests':0 if self.mode=='mock_http' else None,
                'request_parameters':{k:v for k,v in self.request_records[-1].items() if k!='messages'},
                'serialized_body_sha256':self.wire_body_hashes[-1],
                'messages_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest()}
            if any(s in json.dumps(result,ensure_ascii=False) for s in credential_variants(self.secret)):
                raise GatewayError('credential_in_response')
            return result
        except GatewayError:raise
        except Exception as exc:
            from openai import APITimeoutError,APIStatusError,APIConnectionError
            category=('api_timeout' if isinstance(exc,APITimeoutError) else 'api_rate_limit' if isinstance(exc,APIStatusError) and exc.status_code==429 else 'api_http_error' if isinstance(exc,APIStatusError)
                else 'api_connection_error' if isinstance(exc,APIConnectionError) else 'api_response_error')
            # Fixed enums and an HTTP status only; never stringify an exception
            # (a server/proxy message may contain the credential or other data).
            diagnostics={}
            if isinstance(exc,APIStatusError):diagnostics['http_status']=exc.status_code
            cause=exc;seen=set()
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                for cls,phase in ((self._httpx.ConnectTimeout,'connect'),(self._httpx.ReadTimeout,'read'),
                    (self._httpx.WriteTimeout,'write'),(self._httpx.PoolTimeout,'pool')):
                    if isinstance(cause,cls):diagnostics['timeout_phase']=phase
                cause=cause.__cause__
            raise GatewayError(category,diagnostics or None) from None

    def close(self):self.client.close()


def read():
    header=sys.stdin.buffer.read(4)
    if not header:raise EOFError
    if len(header)!=4:raise GatewayError('truncated_frame')
    size=struct.unpack('!I',header)[0]
    if size>2**20:raise GatewayError('oversized_frame')
    raw=sys.stdin.buffer.read(size)
    if len(raw)!=size:raise GatewayError('truncated_frame')
    return json.loads(raw)


def main():
    protocol=sys.stdout.buffer;gateway=None;token=None
    def reply(status,**values):
        raw=json.dumps(dict(token=token,status=status,**values),allow_nan=False).encode()
        if len(raw)>16384:raise GatewayError('response_frame_limit')
        protocol.write(struct.pack('!I',len(raw))+raw);protocol.flush()
    try:
        init=read();token=init['token'];mode=init['mode']
        if mode=='live':
            if init.get('parent_authorized') is not True:raise GatewayError('authorization_required')
            secret=Path('/credential').read_text().rstrip('\r\n')
        elif mode=='mock_http':
            secret=Path('/credential').read_text() if init.get('synthetic_fd_test') else SYNTHETIC
            if secret!=SYNTHETIC:raise GatewayError('invalid_synthetic_credential')
        else:raise GatewayError('unsupported_mode')
        gateway=Gateway(init['config'],mode=mode,secret=secret,script=init.get('script'),scenario=init.get('scenario','normal'))
        import importlib.metadata as metadata
        reply('ready',credential_environment_present=any('KEY' in k or 'TOKEN' in k for k in os.environ),mode=mode,
            runtime={'python':sys.version,'packages':{n:metadata.version(n) for n in ['openai','httpx']}})
        while True:
            message=read()
            if message.get('token')!=token:raise GatewayError('identity_mismatch')
            if message['kind']=='close':break
            if message['kind']!='query':raise GatewayError('invalid_command')
            reply('response',result=gateway.query(message['messages']))
        reply('closed')
    except EOFError:pass
    except Exception as exc:
        category=exc.category if isinstance(exc,GatewayError) else 'gateway_failure'
        reply('error',category=category,http_requests=gateway.sent if gateway else 0,
            diagnostics=exc.diagnostics if isinstance(exc,GatewayError) else None)
    finally:
        if gateway:
            try:gateway.close()
            except Exception:pass


if __name__=='__main__':main()
