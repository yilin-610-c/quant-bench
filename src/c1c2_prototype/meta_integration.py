"""Trusted local broker for the pinned Meta Agent; CPU Mock only.

The Agent manager and its forked workers never inherit fixtures, oracle or this
module: a separately exec'd public-only namespace connects by bounded JSON.
"""
import argparse
import difflib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from .agent_evaluator import evaluate
from .agent_protocol import Budget, request
from .fixtures import group_witness,random_pair,Fixture
from .isolation import IsolationUnavailable, Worker
from .results import write_json
from .spec import ROOT, PACKAGE, digest_bytes, digest_json,buffer_hash
from .submission import snapshot, runtime_identity, evaluator_identity

UPSTREAM = ROOT/'third_party/meta_kernelagent'
COMMIT = 'e0647170da36ef9b059ac0bd3d60103aa4ed378b'


def verify_upstream(root=UPSTREAM):
    """Original blobs plus explicit unified patch reproduce every runtime byte."""
    manifest=json.loads((root/'upstream_manifest.json').read_text())
    if manifest['commit']!=COMMIT: raise ValueError('wrong upstream commit')
    # Patched bytes are independently pinned in the delivery manifest; originals
    # are retained in original_blobs solely for deterministic patch verification.
    patched=json.loads((root/'adapted_manifest.json').read_text())
    for name, expected in manifest['files'].items():
        source=root/'original_blobs'/name if name in patched['changed_files'] else root/name
        if digest_bytes(source.read_bytes())!=expected: raise ValueError('upstream byte mismatch')
    for name, expected in patched['files'].items():
        if digest_bytes((root/name).read_bytes())!=expected: raise ValueError('adapted byte mismatch')
    diffs=[]
    for name in patched['changed_files']:
        before=(root/'original_blobs'/name).read_text();after=(root/name).read_text()
        diffs.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
            fromfile='upstream/'+name,tofile='adapted/'+name))
    if ''.join(diffs)!=(root/'integration.patch').read_text(): raise ValueError('patch mismatch')
    return {'commit':COMMIT,'upstream_sha256':digest_json(manifest),
            'adapted_sha256':digest_json(patched),'patch_sha256':digest_bytes((root/'integration.patch').read_bytes())}


def configuration(path=None, scenario='normal',task=None):
    default='meta_agent_m8.json' if task=='C2' else 'meta_agent_m7.json'
    value=json.loads((Path(path) if path else ROOT/'configs'/default).read_text())
    if task is not None:value['task']=task
    if value['provider'] not in ('mock','mock_http') or value['base_url'] is not None:
        raise ValueError('M7 permits Mock provider only; no endpoint or credential access')
    if value['upstream_commit']!=COMMIT or value['num_workers']!=1 or value['max_rounds']!=7:
        raise ValueError('unsupported workflow configuration')
    if value['task'] not in ('C1','C2') or value['model_id']!='scripted-cpu-v1':raise ValueError('unconfigured CPU mock task/model')
    if scenario not in ('normal','provider_failure','budget_exhausted','interrupted'):raise ValueError('unknown scenario')
    value['scenario']=scenario
    return value


def coordinator_command(runtime, base_runtime, public, workspace, broker):
    import shutil
    bwrap=shutil.which('bwrap');prlimit=shutil.which('prlimit')
    if not bwrap or not prlimit: raise IsolationUnavailable('namespace tools unavailable; no fallback')
    runtime=Path(runtime).resolve();base=Path(base_runtime).resolve()
    # Worker supplies the single prlimit boundary (30 CPU seconds). Nesting a
    # larger hard limit underneath it would correctly fail with EPERM.
    args=[bwrap,
        '--unshare-all','--unshare-user','--disable-userns','--die-with-parent','--new-session','--cap-drop','ALL',
        '--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
        '--ro-bind',str(base),str(base),'--ro-bind',str(runtime),str(runtime),
        '--ro-bind',str(UPSTREAM),'/upstream','--ro-bind',str(public),'/public',
        '--ro-bind',str(PACKAGE/'meta_agent_bootstrap.py'),'/bootstrap.py',
        '--bind',str(workspace),'/work','--bind',str(broker),'/broker',
        '--proc','/proc','--dev','/dev','--tmpfs','/tmp','--chdir','/work','--clearenv',
        '--setenv','PATH','/usr/bin','--setenv','HOME','/tmp','--setenv','CUDA_VISIBLE_DEVICES','',
        '--setenv','PYTHONDONTWRITEBYTECODE','1','--',str(runtime/'bin/python'),'-I','/bootstrap.py']
    return args


def receive(stream):
    def read(n):
        buf=bytearray()
        while len(buf)<n:
            part=stream.recv(n-len(buf))
            if not part:raise ValueError('truncated broker frame')
            buf.extend(part)
        return bytes(buf)
    size=struct.unpack('!I',read(4))[0]
    if size>2**20:raise ValueError('oversized broker request')
    result=json.loads(read(size))
    if not isinstance(result,dict):raise ValueError('broker message must be an object')
    return result


def materialize(message, destination):
    """Never accept Agent-side paths; reconstruct a bounded regular-file tree."""
    files=message.get('files')
    if not isinstance(files,dict) or not 1<=len(files)<=128:raise ValueError('invalid file set')
    checked={};size=0
    for name,text in files.items():
        if not isinstance(name,str) or not isinstance(text,str):raise ValueError('text files required')
        path=PurePosixPath(name)
        if not path.parts or path.is_absolute() or '..' in path.parts or path.as_posix()!=name or '\\' in name:
            raise ValueError('unsafe relative submission path')
        raw=text.encode();size+=len(raw)
        if len(raw)>2**20 or size>8*2**20:raise ValueError('source size limit')
        checked[name]=raw
    destination.mkdir(parents=True,exist_ok=False)
    for name,raw in checked.items():
        path=destination/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    return snapshot(destination,destination.with_name(destination.name+'-snapshot'),
        message['entrypoint'],message.get('dependencies'),message.get('compile_config'))


def generation_gate(budget):
    """Parent-authoritative search gate; generation does not consume evaluation slots."""
    with budget.locked() as (data,now):
        if now-data['started']>=1680 or len(data['attempts'])>=7:
            raise ValueError('budget_exhausted')
        if any(a['status']=='reserved' or a.get('gpu_worker_wall_seconds') is None for a in data['attempts']):
            raise ValueError('unsettled_usage')


def integration_fixture(task):
    if task=='C1':return group_witness(True)
    # Independent construction, not the public hand-worked witness. Future
    # activations stay parent-only until the corresponding run command.
    _,base=random_pair((2,3,256),17)
    x=base.calls[0]['X']
    return Fixture('meta-c2-runtime-sequence','C2',base.weight,
        [{'X':x.copy()},{'X':(x*2).astype(x.dtype)},{'X':x.copy()}],seed=17)


def run(output, agent_runtime, *, scenario='normal',task=None,config_path=None,gateway_runtime=None):
    config=configuration(config_path,scenario=scenario,task=task);upstream=verify_upstream()
    if config['provider']=='mock_http' and not gateway_runtime:raise ValueError('explicit isolated gateway runtime required')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    budget=Budget(out/'budget.json','meta-m7-'+out.name);budget.start()
    env=runtime_identity();evaluator=evaluator_identity()
    # Separate runtime attestation. This subprocess cannot access credentials:
    # its exact command imports metadata only, with an explicit clean env.
    runtime=Path(agent_runtime).resolve()
    runtime_info=json.loads(subprocess.check_output([str(runtime/'bin/python'),'-I','-c',
        'import sys,importlib.metadata,importlib.util,json;from pathlib import Path;print(json.dumps({"python":sys.version,"base_prefix":sys.base_prefix,"venv_config":(Path(sys.prefix)/"pyvenv.cfg").read_text(),"packages":{d.metadata["Name"]:{"version":d.version,"location":str(d.locate_file(""))} for d in importlib.metadata.distributions()},"imports":{n:importlib.util.find_spec(n).origin for n in ["jinja2","dotenv","requests"]}}))'],
        env={'PATH':os.defpath},text=True))
    gateway_info=None;gateway_config=None;gateway_script=None
    if config['provider']=='mock_http':
        gateway_info=json.loads(subprocess.check_output([str(Path(gateway_runtime)/'bin/python'),'-I','-c',
            'import sys,importlib.metadata as m,json;print(json.dumps({"python":sys.version,"base_prefix":sys.base_prefix,"packages":{n:{"version":m.version(n),"location":str(m.distribution(n).locate_file(""))} for n in ["openai","httpx","pydantic"]}}))'],
            env={'PATH':os.defpath},text=True))
        gateway_config={'provider':'openai_compatible','model_id':config['model_id'],'model_version':'synthetic-v1',
            'base_url':'https://provider.invalid/v1','sampling':{'temperature':.8},'max_output_tokens':2048,
            'max_response_bytes':8192,'request_timeout_seconds':5,'max_requests':3}
        from .meta_agent_bootstrap import mock_source
        gateway_script=['```python\n'+mock_source(config['task'],s)+'\n```' for s in ['syntax','numerical','correct']]
    fixture=integration_fixture(config['task'])
    fixture_identity=digest_json({'task':fixture.task,'weight':{k:buffer_hash(v) for k,v in fixture.weight.arrays().items()},
        'calls':[{k:buffer_hash(v) for k,v in call.items()} for call in fixture.calls]})
    config['denied_paths']=[str(ROOT/'src/c1c2_prototype/oracle.py'),str(ROOT/'src/c1c2_prototype/reference.py'),
        str(ROOT/'src/c1c2_prototype/int8_candidate.py'),str(out/'budget.json'),str(out/'private-canary.txt'),
        str(out/'evaluation-0/trusted-fixture.npz')]
    integration_scope={'upstream':upstream,'config_sha256':digest_json(config),'fixture_sha256':fixture_identity,
        'adapter_sha256':digest_bytes((PACKAGE/'meta_agent_bootstrap.py').read_bytes()),
        'runtime':runtime_info,'evaluator_sha256':evaluator,'environment_sha256':env['sha256']}
    if gateway_info:integration_scope['gateway']={'runtime':gateway_info,'config':gateway_config,
        'bootstrap_sha256':digest_bytes((PACKAGE/'api_gateway_bootstrap.py').read_bytes())}
    integration_sha=digest_json(integration_scope)
    workspace=out/'agent-workspace';workspace.mkdir()
    (out/'private-canary.txt').write_text('synthetic private canary; never model credentials')
    write_json(workspace/'config.json',config)
    public=out/'public';public.mkdir()
    introduction=('Implement public Candidate(device), prepare(W, static_spec), run(context, task, inputs, Y), release(context). '
        'This CPU mock tests the workflow only. Mathematical C1/C2 contract and ABI are in contract.md and api.py. '
        'Do not generate kernel_function or execute local tests. Evaluator feedback alone determines correctness; compressed admission is separate. '
        'Compressed track forbids complete reconstructed weight in prepare or global workspace; packed layouts, tile-local computation, algebraic transformations and multiple kernels are allowed. '
        'CPU mock success does not grant admission. The complete public specification follows, since API providers cannot read workspace files.')
    (public/'api.py').write_bytes((ROOT/'pilot/api.py').read_bytes())
    (public/'contract.md').write_bytes((ROOT/'contracts/c1_c2_semantic_contract_v0.1.md').read_bytes())
    (public/'task.txt').write_text(introduction+'\n\n'+(public/'contract.md').read_text()+'\n\nPublic API:\n'+
        (public/'api.py').read_text()+'\n\nExploratory policy:\n'+(ROOT/'configs/exploratory_policy.json').read_text())
    (public/'visible_test.txt').write_text('Public C1 examples: group-dependent 1+2=3; zero correction 3*(7-5)=6. '
        'prepare receives only fixed weights, run consumes the current activation. Submission entrypoint entry:Candidate.')
    if config['task']=='C2':
        (public/'visible_c2.py').write_bytes((ROOT/'pilot/visible_c2_m8.py').read_bytes())
        (public/'visible_test.txt').write_text('C2 primary: FP16 X -> current per-row A8 -> packed W4 linear. '
            'A8 is part of run; direct FP16 linear is a different function. Public witness: '+(public/'visible_c2.py').read_text())
    write_json(out/'identity.json',dict(integration_scope,config=config,integration_sha256=integration_sha,
        agent_boundary='network-disabled public-only namespace; no hidden fixture inheritance'))
    records=[];terminal=None;started=time.monotonic();gateway=None;prompt_records=[]
    if scenario in ('budget_exhausted','interrupted'):
        count=7 if scenario=='budget_exhausted' else 1
        for i in range(count):
            req=request(budget.trajectory,'precondition-'+str(i),fixture.task,'synthetic-source',env['sha256'],evaluator)
            budget.reserve(req)
            if scenario!='interrupted':budget.settle(req['attempt_id'],cpu_wall=0,gpu_wall=0,outcome='synthetic_precondition')
    # Short socket path avoids AF_UNIX's platform path-length limit. Only this
    # empty socket directory is mounted into Agent; results/ledger remain hidden.
    with tempfile.TemporaryDirectory(prefix='m7-broker-') as temporary:
        server=socket.socket(socket.AF_UNIX);server.bind(temporary+'/evaluator.sock');server.listen(2)
        args=coordinator_command(runtime,runtime_info['base_prefix'],public,workspace,temporary)
        write_json(out/'invocation.json',{'argv':args,'environment':'clean','gpu_executed':False})
        coordinator=Worker(args,out/'coordinator.stderr.log',timeout=180)
        process=coordinator.process
        try:
            if gateway_info:
                from .api_gateway import GatewayClient
                gateway=GatewayClient(gateway_runtime,gateway_info['base_prefix'],gateway_config,out/'gateway',script=gateway_script,
                    scenario='http_error' if scenario=='provider_failure' else 'normal')
            deadline=time.monotonic()+180
            while process.poll() is None:
                if time.monotonic()>=deadline:terminal='coordinator_timeout';break
                if not select.select([server],[],[],.1)[0]:continue
                connection,_=server.accept()
                with connection:
                    connection.settimeout(5)
                    try:
                        message=receive(connection)
                        if message['kind']=='generation_gate':
                            generation_gate(budget);response={'allowed':True}
                        elif message['kind']=='model_request':
                            from .api_gateway import authorize_messages,expected_messages
                            if gateway is None:raise ValueError('gateway not configured')
                            generation_gate(budget)
                            expected=expected_messages((public/'task.txt').read_text(),(public/'visible_test.txt').read_text(),prompt_records)
                            allowed=authorize_messages(message,config['model_id'],expected)
                            response=gateway.query(allowed)
                            write_json(out/'allowed_model_prompts.json',{'scope':'public/source/sanitized feedback only',
                                'requests':[{'parameters':r['request_parameters'],'messages_sha256':r['messages_sha256']}
                                            for r in gateway.responses if 'request_parameters' in r]})
                        elif message['kind'] in ('evaluate','final'):
                            final=message['kind']=='final';index=len(records)
                            proposal=out/f'proposal-{index}'
                            manifest=materialize(message,proposal)
                            # Context prefix binds upstream/config/runtime/fixture
                            # to the existing M6 request without a second protocol.
                            req=request(budget.trajectory,'attempt-'+integration_sha[:16]+'-'+str(index),fixture.task,manifest['sha256'],env['sha256'],evaluator,final)
                            record,clean=evaluate(fixture,proposal.with_name(proposal.name+'-snapshot'),manifest,
                                req,out/f'evaluation-{index}',budget=budget)
                            records.append({'request':req,'feedback':clean,'feedback_sha256':digest_json(clean),
                                'integration_sha256':integration_sha,
                                'submission_sha256':manifest['sha256'],'final':final})
                            write_json(out/'attempts.json',records)
                            if not final:prompt_records.append({'source':message['files']['entry.py'],'feedback':clean})
                            response={'feedback':clean}
                        else:raise ValueError('unknown request')
                    except (ValueError,KeyError,TypeError,TimeoutError,OSError,RecursionError,RuntimeError):
                        # No internal exception strings/paths returned to Agent.
                        terminal='request_rejected';response={'terminal':terminal}
                    raw=json.dumps(response,allow_nan=False).encode()
                    connection.sendall(struct.pack('!I',len(raw))+raw)
            if process.poll() is None:os.killpg(process.pid,signal.SIGKILL)
            code=process.wait(timeout=5)
        finally:
            if process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait()
            process_record=coordinator.close();write_json(out/'coordinator_exit.json',process_record)
            if gateway:gateway.close()
            server.close()
    calls=[json.loads(line) for line in (workspace/'calls.jsonl').read_text().splitlines()] if (workspace/'calls.jsonl').exists() else []
    categories=[a['feedback']['failure_category'] for a in records]
    required={'TritonKernelAgent.generate_kernel','TritonKernelAgent._generate_kernel_seeds',
        'WorkerManager.run_verification','worker_process','AdaptedWorker.run','AdaptedWorker._refine_kernel'}
    observed={c['event'] for c in calls}
    boundary=next((c for c in calls if c['event']=='coordinator_boundary'),{})
    boundary_pass=(boundary and not boundary['credential_present'] and not boundary['cuda_nodes']
        and not any(boundary['denied_paths_visible'].values()) and boundary['network_connect_errno']!=0)
    clean_exit=(code==0 and not process_record['timeout'] and not process_record['live_observed_descendants_after_cleanup']
        and not process_record['unexpected_trailing_data'] and process_record['output_pipe_closed'])
    if gateway:
        from .api_gateway import gateway_exit_valid
        clean_exit=clean_exit and gateway_exit_valid(gateway.exit)
    passed=(clean_exit and required<=observed and boundary_pass and categories==['build_error','incorrect_numerical',None,None]
        and records[-1]['final'] and records[-2]['submission_sha256']==records[-1]['submission_sha256'])
    summary={'version':'meta-integration-v1','status':'pass' if passed else 'failed_or_stopped',
        'scenario':scenario,'task':fixture.task,'provider_mode':config['provider'],'returncode':code,'terminal':terminal,'attempts':records,
        'gateway_exit':gateway.exit if gateway else None,
        'coordinator_exit':process_record,
        'calls':calls,'upstream':upstream,'coordinator_boundary_passed':bool(boundary_pass),
        'required_upstream_calls_observed':required<=observed,
        'actual_cpu_controller_wall_seconds':time.monotonic()-started,
        'gpu':{'status':'not_measured','value':None},'real_model':{'status':'not_executed','value':None},
        'compressed_admission':'unknown','global_ready':False}
    write_json(out/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--agent-runtime',type=Path,required=True)
    parser.add_argument('--scenario',choices=['normal','provider_failure','budget_exhausted','interrupted'],default='normal')
    parser.add_argument('--task',choices=['C1','C2']);parser.add_argument('--config',type=Path)
    parser.add_argument('--gateway-runtime',type=Path)
    args=parser.parse_args();result=run(args.output,args.agent_runtime,scenario=args.scenario,task=args.task,
        config_path=args.config,gateway_runtime=args.gateway_runtime)
    print(json.dumps({'status':result['status'],'scenario':result['scenario'],'gpu_executed':False}))
    return 0 if result['status']=='pass' else 1


if __name__=='__main__':raise SystemExit(main())
