"""Trusted, bounded Meta API bridge and separately authorized single-call smoke.

No SDK/key import in this parent. Coordinator never receives credential FDs or
network access. The private gateway is the only network/key-bearing process.
"""
import argparse
from datetime import datetime,timezone
from decimal import Decimal,InvalidOperation
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import uuid
from .isolation import Worker,IsolationUnavailable,ProtocolError
from .spec import ROOT,PACKAGE,digest_bytes,digest_json
from .results import write_json
from .agent_protocol import Budget

SMOKE_MESSAGES=[{'role':'user','content':'Reply with a short acknowledgement. This is an explicitly authorized API connectivity smoke, not an Agent capability experiment.'}]


def smoke_scope(config):
    return {'provider':config['provider'],'model_id':config['model_id'],'model_version':config.get('model_version'),
        'base_url':config['base_url'],'max_output_tokens':config['max_output_tokens'],
        'credential_injection':'inherited_fd_to_gateway_only','config_sha256':digest_json(config),
        'gateway_sha256':digest_bytes((PACKAGE/'api_gateway_bootstrap.py').read_bytes()),
        'parent_sha256':digest_bytes(Path(__file__).read_bytes()),'public_messages_sha256':digest_json(SMOKE_MESSAGES),
        'sdk_lock_sha256':digest_bytes((ROOT/'configs/api_gateway_m8_requirements.lock').read_bytes())}


def gateway_exit_valid(record):
    return bool(record and record.get('returncode')==0 and record.get('timeout') is False
        and not record.get('live_observed_descendants_after_cleanup')
        and record.get('output_pipe_closed') is True and record.get('unexpected_trailing_data') is False)


def expected_messages(task_text,visible_text,attempts):
    """Reconstruct the pinned upstream's public-only prompt, not arbitrary text.

    Same Jinja templates and original history formatting; tests compare actual
    original worker prompts. No evaluator record/log/fixture is accepted here.
    """
    from jinja2 import Environment
    from .meta_agent_bootstrap import GENERATION_TEMPLATE,REFINEMENT_TEMPLATE
    env=Environment(trim_blocks=True,lstrip_blocks=True)
    if not attempts:
        text=env.from_string(GENERATION_TEMPLATE).render(problem_description=task_text,test_code=visible_text)
    else:
        history='\n\nPREVIOUS ATTEMPTS:\n'
        for i,item in enumerate(attempts[-8:]):
            feedback=json.dumps(item['feedback'],sort_keys=True)
            history+=f'\nAttempt {i+1}:\nKernel code:\n```python\n{item["source"][:500]}...\n```\n'
            history+=f'Error: {feedback[:2000]}\n'
        text=env.from_string(REFINEMENT_TEMPLATE).render(problem_description=task_text,test_code=visible_text,
            kernel_code=attempts[-1]['source'],error_info={'stderr':json.dumps(attempts[-1]['feedback'],sort_keys=True)},history_context=history)
    return [{'role':'user','content':text}]


def authorize_messages(message,model,expected):
    if (set(message)!={'kind','model','messages'} or message['kind']!='model_request' or message['model']!=model
        or message['messages']!=expected):
        raise ValueError('model prompt is not the trusted public/history/feedback projection')
    return expected


def gateway_command(runtime,base_runtime,*,mode,credential_fd=None,synthetic_fd_test=False):
    bwrap=shutil.which('bwrap')
    if not bwrap:raise IsolationUnavailable('gateway requires namespace; no fallback')
    if mode not in ('mock_http','live'):raise ValueError('invalid gateway mode')
    args=[bwrap,'--unshare-all']
    if mode=='live':args+=['--share-net','--dir','/etc','--ro-bind','/etc/resolv.conf','/etc/resolv.conf']
    args+=['--unshare-user','--disable-userns','--die-with-parent','--new-session','--cap-drop','ALL',
        '--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
        '--ro-bind',str(Path(base_runtime).resolve()),str(Path(base_runtime).resolve()),
        '--ro-bind',str(Path(runtime).resolve()),str(Path(runtime).resolve()),
        '--ro-bind',str(ROOT/'third_party/meta_kernelagent'),'/upstream',
        '--ro-bind',str(PACKAGE/'api_gateway_bootstrap.py'),'/bootstrap.py',
        '--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/run']
    if mode=='live' or synthetic_fd_test:
        if type(credential_fd)!=int or credential_fd<3:raise ValueError('explicit inherited credential FD required')
        # bubblewrap consumes the FD; the evaluator parent never reads its bytes.
        args+=['--perms','0400','--ro-bind-data',str(credential_fd),'/credential']
    elif credential_fd is not None:raise ValueError('Mock must not receive credentials')
    args+=['--clearenv','--setenv','PATH','/usr/bin','--setenv','HOME','/tmp',
        '--setenv','CUDA_VISIBLE_DEVICES','','--setenv','PYTHONDONTWRITEBYTECODE','1',
        '--chdir','/tmp','--',str(Path(runtime).resolve()/'bin/python'),'-I','/bootstrap.py']
    return args


class GatewayClient:
    def __init__(self,runtime,base_runtime,config,output,*,mode='mock_http',script=None,scenario='normal',credential_fd=None,synthetic_fd_test=False):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.config=config;self.mode=mode;self.responses=[];self.token=uuid.uuid4().hex
        self.worker=Worker(gateway_command(runtime,base_runtime,mode=mode,credential_fd=credential_fd,synthetic_fd_test=synthetic_fd_test),
            self.output/'private-gateway.stderr.log',timeout=min(120,config['request_timeout_seconds']*config['max_requests']+15),
            pass_fds=() if credential_fd is None else (credential_fd,))
        if mode=='live' and credential_fd is not None:os.close(credential_fd)
        write_json(self.output/'invocation.json',{'argv':self.worker.process.args,'mode':mode,
            'config_sha256':digest_json(config),'credential_bytes_in_parent':False,
            'network':'disabled' if mode=='mock_http' else 'approved endpoint via origin-locked client'})
        self.exit=None
        try:
            self.worker.send({'token':self.token,'mode':mode,'config':config,'script':script,'scenario':scenario,
                              'parent_authorized':mode=='live','synthetic_fd_test':synthetic_fd_test})
            self.ready=self.worker.receive(self.token,'ready')
            if self.ready['runtime']['packages']!={'openai':'2.53.0','httpx':'0.28.1'}:
                raise ValueError('gateway SDK runtime differs from reviewed versions')
            write_json(self.output/'ready.json',self.ready)
        except BaseException:
            self.exit=self.worker.close();write_json(self.output/'exit.json',self.exit);raise

    def query(self,messages):
        self.worker.send({'token':self.token,'kind':'query','messages':messages})
        message=self.worker.receive(self.token)
        if message.get('status')!='response':
            raw=message.get('diagnostics');diagnostics={}
            if isinstance(raw,dict):
                if raw.get('timeout_phase') in ('connect','read','write','pool'):
                    diagnostics['timeout_phase']=raw['timeout_phase']
                if type(raw.get('http_status'))==int and 100<=raw['http_status']<=599:
                    diagnostics['http_status']=raw['http_status']
            self.responses.append({'failure_category':message.get('category','gateway_protocol_error'),
                'http_requests':message.get('http_requests'),'scope':self.mode,
                'diagnostics':diagnostics or None})
            write_json(self.output/'responses.json',self.responses)
            raise RuntimeError('gateway request failed; no fallback')
        result=message['result'];self.responses.append(result)
        write_json(self.output/'responses.json',self.responses)
        return result

    def close(self):
        if self.exit is not None:return self.exit
        try:
            self.worker.send({'token':self.token,'kind':'close'})
            self.worker.receive(self.token,'closed')
        except (OSError,ProtocolError,TimeoutError):pass
        self.exit=self.worker.close();write_json(self.output/'exit.json',self.exit)
        return self.exit


def live_gate(config,approval,*,execute,credential_fd,ledger,output):
    if not execute:return {'status':'prepared_only','api_executed':False}
    from .api_gateway_bootstrap import safe_config
    safe_config(config)
    if credential_fd is None or credential_fd<3 or not ledger or not output:raise ValueError('explicit FD/ledger/output required')
    if Path(output).exists():raise ValueError('new output required')
    if config['max_requests']!=1:raise ValueError('single-call smoke only')
    required=smoke_scope(config)
    if approval.get('scope')!=required or not approval.get('approval_id') or not approval.get('explicit_authorization_note'):
        raise ValueError('separate model/endpoint/token/credential approval required')
    try:
        deadline=datetime.fromisoformat(approval['valid_until_utc'])
        if deadline.tzinfo is None or datetime.now(timezone.utc)>=deadline:raise ValueError('approval expired')
    except (KeyError,TypeError):raise ValueError('bounded approval expiry required') from None
    if approval.get('ledger_sha256')!=digest_bytes(str(Path(ledger).resolve()).encode()):
        raise ValueError('approval must bind one ledger; cannot replay with a new ledger')
    try:
        cap=Decimal(str(config['max_total_cost_usd']));bound=Decimal(str(approval['cost_bound']['maximum_request_cost_usd']))
        if not cap.is_finite() or not bound.is_finite() or not 0<bound<=cap:raise ValueError('cost cap unavailable')
    except (KeyError,InvalidOperation):raise ValueError('reviewed cost ceiling required') from None
    bound_evidence=approval['cost_bound'].get('evidence')
    if not bound_evidence or not approval['cost_bound'].get('basis'):
        raise ValueError('provider spending guard or reviewed worst-case quote evidence required')
    for item in bound_evidence:
        if digest_bytes(Path(item['path']).read_bytes())!=item['sha256']:raise ValueError('cost evidence mismatch')
    from .api_gateway_bootstrap import LUNA_PROFILE,luna_preflight
    if config.get('request_profile')==LUNA_PROFILE:
        quote=luna_preflight(config)
        if bound!=Decimal(quote['maximum_request_cost_usd']):raise ValueError('Luna cost bound mismatch')
        try:
            checked=datetime.fromisoformat(approval['official_pricing_rechecked_at_utc'])
            age=(datetime.now(timezone.utc)-checked).total_seconds()
            if checked.tzinfo is None or not 0<=age<=3600:raise ValueError('fresh official quote review required')
        except (KeyError,TypeError):raise ValueError('fresh official quote review required') from None
        checks=approval.get('account_checks',{})
        if any(checks.get(k) is not True for k in ('balance_reviewed','model_access_reviewed',
            'spend_controls_reviewed','standard_global_text_confirmed','pricing_unchanged_confirmed')):
            raise ValueError('user-controlled account preflight required')
    return {'status':'separately_authorized','api_executed':False,'scope':required,
            'cost_bound_is':'operator-reviewed admission bound, not measured billing'}


def smoke(options):
    # Default branch does not load a config, credential FD, SDK or environment key.
    if not options.execute_real_api:return {'status':'prepared_only','api_executed':False}
    if not all(getattr(options,k,None) for k in ['config','approval','gateway_runtime','output','ledger']):
        raise ValueError('explicit config/approval/runtime/output/ledger required')
    config=json.loads(Path(options.config).read_text());approval=json.loads(Path(options.approval).read_text())
    live_gate(config,approval,execute=True,credential_fd=options.credential_fd,ledger=options.ledger,output=options.output)
    from .api_gateway_bootstrap import LUNA_PROFILE,luna_preflight
    quote=luna_preflight(config) if config.get('request_profile')==LUNA_PROFILE else None
    budget=Budget(options.ledger,'api-smoke-'+approval['approval_id'])
    with budget.locked() as (data,now):
        if data.get('api_requests'):raise ValueError('approved single-call API reservation already consumed/unsettled')
        data['api_requests']=[{'status':'reserved','config_sha256':digest_json(config),
            'reserved_at':now,'maximum_cost_usd':config['max_total_cost_usd'],'pre_send_cost_bound':quote}]
    out=Path(options.output);out.mkdir(parents=True,exist_ok=False)
    write_json(out/'pre_send.json',{'scope':smoke_scope(config),'cost_bound':quote,'api_executed':False})
    gateway=None;result={'status':'failed','api_executed':'unknown','cost':{'status':'not_measured','value':None}}
    try:
        # Read only the explicit runtime's interpreter metadata, not keys.
        import subprocess
        base=subprocess.check_output([str(Path(options.gateway_runtime)/'bin/python'),'-I','-c','import sys;print(sys.base_prefix)'],
            env={'PATH':os.defpath},text=True).strip()
        gateway=GatewayClient(options.gateway_runtime,base,config,out/'gateway',mode='live',credential_fd=options.credential_fd)
        response=gateway.query(SMOKE_MESSAGES)
        from .api_gateway_bootstrap import LUNA_PROFILE,luna_preflight
        m9=config.get('request_profile')==LUNA_PROFILE
        result={'status':'incomplete_usage' if m9 and response['usage'] is None else 'pass',
            'api_executed':True,'response':response,'config_sha256':digest_json(config),
            'approval_id':approval['approval_id'],'cost':response['cost']}
        if m9:result['pre_send_cost_bound']=luna_preflight(config)
    finally:
        if gateway:result['gateway_exit']=gateway.close()
        if gateway and not gateway_exit_valid(result['gateway_exit']):
            result['status']='failed_execution'
        write_json(out/'result.json',result)
        with budget.locked() as (data,now):
            item=data['api_requests'][0]
            if result['status']=='pass' and gateway_exit_valid(result['gateway_exit']):
                item.update(status='settled',http_requests=1,settled_at=now,usage=result['response']['usage'])
            # A failed/unknown send remains reserved. No automatic retries.
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute-real-api',action='store_true');p.add_argument('--config',type=Path)
    p.add_argument('--approval',type=Path);p.add_argument('--gateway-runtime',type=Path)
    p.add_argument('--credential-fd',type=int);p.add_argument('--ledger',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();result=smoke(args);print(json.dumps({'status':result['status'],'api_executed':result['api_executed']}))
    return 0 if result['status'] in ('prepared_only','pass') else 1


if __name__=='__main__':raise SystemExit(main())
