"""Default-off H100 inputs-only execution preparation, not an isolation approval.

M7 supplies a separate adapter and fail-closed admission gates. GPU execution
requires a later operator authorization and environment-scoped evidence. No SSH,
automatic device selection, dependency installation, or CUDA import here.
"""
import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from .spec import ROOT,PACKAGE,digest_bytes,digest_json
from .results import write_json
from .isolation import IsolationUnavailable


def validate_gate(options, identity):
    if not options.execute_gpu:return {'status':'prepared_only','gpu_executed':False}
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',options.gpu_uuid or ''):raise ValueError('fixed valid GPU UUID required')
    for field in ('allocation_note','output','ledger','receipt','device_manifest'):
        if not getattr(options,field,None):raise ValueError('missing required execution parameter: '+field)
    if Path(options.output).exists():raise ValueError('independent new output required')
    receipt=json.loads(Path(options.receipt).read_text())
    if receipt.get('scope')!=identity:raise ValueError('precondition identity mismatch')
    required={'namespace','inputs_only','device_mapping','native_execution_policy','resource_limits'}
    if not isinstance(receipt.get('checks'),dict) or set(receipt['checks'])!=required:raise IsolationUnavailable('incomplete GPU preconditions')
    for key,entry in receipt['checks'].items():
        if not isinstance(entry,dict) or entry.get('status')!='passed_review' or not entry.get('evidence'):
            raise IsolationUnavailable('GPU precondition not reviewed: '+key)
        for item in entry['evidence']:
            if digest_bytes(Path(item['path']).read_bytes())!=item['sha256']:
                raise IsolationUnavailable('GPU precondition evidence mismatch')
    if receipt.get('candidate_scope')!='known_reviewed_source_only':
        raise IsolationUnavailable('M7 has no arbitrary-native GPU sandbox approval')
    return {'status':'operator_preconditions_present','gpu_executed':False,
            'trust':'operator-scoped evidence; not automatic security attestation'}


def gpu_identity(manifest,runtime,profile,gpu_uuid):
    from .submission import evaluator_identity
    from .spec import CONTRACT,POLICY
    value={'source_sha256':manifest['sha256'],'contract_sha256':digest_bytes(CONTRACT.read_bytes()),
        'policy_sha256':digest_json(POLICY),'evaluator_sha256':evaluator_identity(),
        'profile_sha256':digest_json(profile),'runtime_sha256':runtime['sha256'],'gpu_uuid':gpu_uuid,
        'isolation_adapter_sha256':digest_bytes((PACKAGE/'gpu_agent_bootstrap.py').read_bytes())}
    return dict(value,sha256=digest_json(value))


def namespace_command(manifest, runtime, submission, public, data, gpu_uuid):
    """Exact device nodes and reviewed runtime mounts; no wildcard /dev bind."""
    import shutil
    bwrap=shutil.which('bwrap')
    if not bwrap:raise IsolationUnavailable('bubblewrap absent; no fallback')
    selected=manifest['device_node']
    if not re.fullmatch(r'/dev/nvidia[0-9]+',selected):raise ValueError('one physical GPU node required')
    nodes=[selected,'/dev/nvidiactl','/dev/nvidia-uvm']
    for p in nodes:
        if not stat.S_ISCHR(Path(p).stat().st_mode):raise IsolationUnavailable('GPU device node unavailable')
    libs=manifest['driver_libraries']
    if not libs or any(not Path(p).is_absolute() or not Path(p).is_file() for p in libs):
        raise IsolationUnavailable('explicit driver library closure required')
    args=[bwrap,'--unshare-all','--unshare-user','--disable-userns','--die-with-parent','--new-session','--cap-drop','ALL',
        '--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
        '--ro-bind',str(Path(runtime).resolve()),'/opt/runtime',
        '--ro-bind',str(Path(submission).resolve()),'/submission','--ro-bind',str(Path(public).resolve()),'/public',
        '--ro-bind',str(PACKAGE/'gpu_agent_bootstrap.py'),'/bootstrap.py','--bind',str(Path(data).resolve()),'/data',
        '--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/driver']
    for p in nodes:args+=['--dev-bind',p,p]
    for p in libs:args+=['--ro-bind',str(Path(p).resolve()),'/driver/'+Path(p).name]
    # Runtime mount closure is operator reviewed. Reject broad host filesystem
    # mounts: adding /home or the research checkout would expose hidden content.
    for mount in manifest.get('runtime_mounts',[]):
        p=Path(mount).resolve()
        if p in (Path('/'),Path('/home'),ROOT) or not p.is_dir():raise ValueError('unsafe runtime mount')
        if ROOT.is_relative_to(p) or p.is_relative_to(ROOT):raise ValueError('runtime mount exposes research checkout')
        args+=['--ro-bind',str(p),str(p)]
    args+=['--clearenv','--setenv','PATH','/opt/runtime/bin:/usr/bin','--setenv','HOME','/tmp',
        '--setenv','CUDA_VISIBLE_DEVICES',gpu_uuid,'--setenv','LD_LIBRARY_PATH','/driver',
        '--setenv','PYTHONDONTWRITEBYTECODE','1','--chdir','/submission','--','/opt/runtime/bin/python','-I','/bootstrap.py']
    return args


def resource_snapshot(gpu_uuid,output=None):
    """Read-only targeted NVML CLI evidence, never an allocation or card search."""
    commands=[['nvidia-smi','-i',gpu_uuid,'--query-gpu=uuid,minor_number,memory.used,utilization.gpu','--format=csv,noheader,nounits'],
        ['nvidia-smi','-i',gpu_uuid,'--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits']]
    records=[]
    try:
        for argv in commands:
            item={'argv':argv,'returncode':None,'stdout':None,'stderr':None,'status':'query_started'};records.append(item)
            r=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=10)
            item.update(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,status='query_completed')
    finally:
        if output:write_json(output,{'records':records,'status':'raw_observation_before_validation','monotonic':time.monotonic()})
    if any(r['returncode'] for r in records):raise IsolationUnavailable('resource query unavailable')
    fields=[v.strip() for v in records[0]['stdout'].strip().split(',')]
    if len(fields)!=4 or fields[0].lower()!=gpu_uuid.lower():raise IsolationUnavailable('resource device mismatch')
    if records[1]['stdout'].strip() or not 0<=int(fields[2])<=64 or int(fields[1])<0 or not 0<=int(fields[3])<=100:
        raise IsolationUnavailable('GPU contexts/memory/status not clear')
    return {'records':records,'device_minor':int(fields[1]),'clear_context_and_memory':True,
            'historical_utilization_percent':int(fields[3]),'monotonic':time.monotonic()}


def evaluate_gpu(fixture,snapshot,manifest,options):
    """Future known-source smoke; not an approved unknown-native GPU runner.

    Shares M6 oracle, buffers, comparison, sanitizer and durable budget. Device
    mutation/timing claims are explicitly separate from parent observations.
    """
    import uuid
    import numpy as np
    from .agent_evaluator import Buffers
    from .agent_protocol import Budget,request,binding,feedback
    from .fixtures import validate_fixture,save_fixture
    from .runner import verified_expectations
    from .results import compare_output
    from .submission import runtime_identity,verify_snapshot
    from .isolation import Worker,ProtocolError
    from .verdict import case_verdict
    verify_snapshot(snapshot,manifest)
    environment=runtime_identity();profile=json.loads(Path(options.profile).read_text())
    identity=gpu_identity(manifest,environment,profile,options.gpu_uuid)
    validate_gate(options,identity)
    device_manifest=json.loads(Path(options.device_manifest).read_text())
    receipt=json.loads(Path(options.receipt).read_text())
    if receipt.get('device_manifest_sha256')!=digest_json(device_manifest):
        raise IsolationUnavailable('device manifest not covered by reviewed preconditions')
    budget=Budget(options.ledger,'gpu-smoke-'+options.gpu_uuid);budget.start()
    validate_fixture(fixture);targets=verified_expectations(fixture)
    # All smoke stages must use the same ledger. Controller deadline includes
    # startup, CPU oracle and resource observation, not just timed CUDA work.
    with budget.locked() as (ledger,now):
        if now-ledger['started']>=600:raise ValueError('600-second smoke exhausted')
        remaining=600-(now-ledger['started'])
    req=request(budget.trajectory,options.attempt,fixture.task,manifest['sha256'],identity['sha256'],identity['evaluator_sha256'])
    reservation=budget.reserve(req);timeout=min(120,reservation['max_worker_seconds'],remaining)
    out=Path(options.output);out.mkdir(parents=True,exist_ok=False)
    record={'producer':'trusted_parent','version':'gpu-smoke-m7-v1','binding':binding(req),
        'request':req,'identity':identity,'execution_valid':False,'correctness':'not_measured',
        'failure_category':None,'cases':[],'worker_reports':[],'release_reported':False,
        'immutability_scope':'parent checks shared host bytes only; device checks untrusted worker report',
        'performance_eligibility':'NOT_VALIDATED','metrics':{name:{'status':'not_measured','value':None}
            for name in ['gpu_flow_ms','synchronized_wall_ms','allocator_transient_bytes','jit_ms']}}
    public=out/'public';public.mkdir();(public/'api.py').write_bytes((ROOT/'pilot/api.py').read_bytes())
    save_fixture(out/'trusted-fixture.npz',fixture,targets)
    data=out/'worker-data';data.mkdir();buffers=Buffers(data);worker=None;clean=False
    start=time.monotonic();actuals={};token=uuid.uuid4().hex
    try:
        before=resource_snapshot(options.gpu_uuid,out/'resource-before.json');write_json(out/'resource-before.json',before)
        if before['historical_utilization_percent']!=0:raise IsolationUnavailable('phase entry not idle')
        if device_manifest['device_node']!='/dev/nvidia'+str(before['device_minor']):
            raise IsolationUnavailable('UUID does not map to requested physical device')
        desc={k:buffers.put('W_'+k,v) for k,v in fixture.weight.arrays().items()}
        names=['W_'+k for k in fixture.weight.arrays()];wbefore=buffers.hashes(names)
        command=namespace_command(device_manifest,sys.prefix,snapshot,public,data,options.gpu_uuid)
        # Resource checks and command construction consume the same reservation;
        # do not grant a fresh full timeout after that setup.
        timeout-=time.monotonic()-start
        if timeout<=0:raise TimeoutError('prelaunch budget exhausted')
        worker=Worker(command,out/'worker.stderr.log',timeout=timeout)
        write_json(out/'invocation.json',{'argv':worker.process.args,'allocation_note':options.allocation_note,
            'device_manifest_sha256':digest_json(device_manifest),'identity':identity})
        worker.send({'kind':'prepare','token':token,'entrypoint':manifest['entrypoint'],
            'task':fixture.task,'gpu_uuid':options.gpu_uuid,'weight':desc,
            'static_spec':{'M':targets[0].shape[0],'N':fixture.weight.n,'K':fixture.weight.k,'G':128}})
        initialized=worker.receive(token,'initialized');record['worker_reports'].append(initialized)
        prepared=worker.receive(token)
        if prepared['status']!='prepared':record['failure_category']='build_error';raise ProtocolError('prepare failed')
        record['worker_reports'].append(prepared)
        if buffers.hashes(names)!=wbefore:record['failure_category']='input_mutation';raise ProtocolError('host weight mutation')
        for i,(values,target) in enumerate(zip(fixture.calls,targets,strict=True)):
            desc={k:buffers.put(k,v) for k,v in values.items()}
            yd=buffers.put('Y',np.full(target.shape,np.nan,np.float32));all_names=names+list(values)
            before_hash=buffers.hashes(all_names)
            worker.send({'kind':'run','token':token,'call_index':i,'inputs':desc,'output':yd})
            status=worker.receive(token)
            if status.get('status')!='output' or status.get('call_index')!=i:
                record['failure_category']='run_error';raise ProtocolError('run failed')
            record['worker_reports'].append(status)
            actual=buffers.get('Y');actuals['call_'+str(i)]=actual
            mutations=[k for k,v in buffers.hashes(all_names).items() if before_hash[k]!=v]
            check=case_verdict(compare_output(actual,target),mutations)
            check['device_immutability']={'status':'not_checked','reason':'no independent parent device observation'}
            record['cases'].append(check)
            if not check['passed']:record['failure_category']=check['failure_category'];record['correctness']='fail';break
        else:record['correctness']='pass'
        worker.send({'kind':'release','token':token})
        record['release_reported']=worker.receive(token).get('status')=='released'
        if not record['release_reported']:record['failure_category']='release_error'
        if buffers.hashes(all_names)!=before_hash:record['failure_category']='input_mutation'
    except TimeoutError:record['failure_category']='timeout'
    except (ValueError,OSError,ProtocolError,IsolationUnavailable,subprocess.SubprocessError):
        record['failure_category']=record['failure_category'] or 'isolation_unavailable'
    finally:
        try:process=worker.close() if worker else None
        except Exception:
            process={'returncode':None,'timeout':None,'unexpected_trailing_data':None,
                'live_observed_descendants_after_cleanup':None,'output_pipe_closed':None,'wall_seconds':None}
            record['failure_category']=record['failure_category'] or 'run_error'
        record['process']=process
        if process and (process['returncode'] or process['timeout'] or process['unexpected_trailing_data']
                       or process['live_observed_descendants_after_cleanup'] or not process['output_pipe_closed']):
            record['failure_category']=record['failure_category'] or 'run_error'
        try:
            after=resource_snapshot(options.gpu_uuid,out/'resource-after.json');write_json(out/'resource-after.json',after);clean=True
        except (ValueError,OSError,IsolationUnavailable,subprocess.SubprocessError):
            record['cleanup_status']='unresolved; ledger stays reserved; stop all GPU requests'
        if worker and (process['returncode'] is None or process['live_observed_descendants_after_cleanup']
                       or process['output_pipe_closed'] is not True):
            clean=False
            record['cleanup_status']='unresolved exit/descendants; ledger stays reserved; stop all GPU requests'
        buffers.close()
        try:verify_snapshot(snapshot,manifest)
        except ValueError:record['failure_category']='invalid_submission'
        if actuals:np.savez(out/'actual_outputs.npz',**actuals)
        record['execution_valid']=bool(clean and process and process['returncode']==0 and
            record['failure_category'] is None and record['release_reported'] and len(record['cases'])==len(targets))
        record['trusted_parent_total_wall_seconds']=time.monotonic()-start
        record['gpu_worker_wall_seconds']=process['wall_seconds'] if process else 0
        write_json(out/'result.json',record);write_json(out/'feedback.json',feedback(record,req))
        if clean:budget.settle(req['attempt_id'],cpu_wall=record['trusted_parent_total_wall_seconds'],
            gpu_wall=record['gpu_worker_wall_seconds'],outcome=record['failure_category'] or 'pass',selectable=record['execution_valid'])
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute-gpu',action='store_true');p.add_argument('--gpu-uuid')
    p.add_argument('--allocation-note');p.add_argument('--output',type=Path);p.add_argument('--ledger',type=Path)
    p.add_argument('--receipt',type=Path);p.add_argument('--device-manifest',type=Path)
    p.add_argument('--submission',type=Path);p.add_argument('--entrypoint',default='entry:Candidate')
    p.add_argument('--fixture',type=Path,help='Trusted parent-only fixture; never mounted into candidate')
    p.add_argument('--fixture-metadata',type=Path,help='Trusted fixture task/name/call count')
    p.add_argument('--attempt',default='smoke-0')
    p.add_argument('--profile',type=Path,default=ROOT/'configs/h100_agent_smoke_m7.json')
    a=p.parse_args()
    if not a.execute_gpu:
        print(json.dumps({'status':'prepared_only','gpu_executed':False,'readiness':'H100 NOT VALIDATED',
                         'stages':['resource/isolation','C1/C2','measurement eligibility','budget/cleanup']}));return 0
    # Validate required parameters without importing Torch or opening a device.
    if not a.submission or not a.fixture or not a.fixture_metadata:
        raise ValueError('explicit reviewed submission, parent fixture and metadata required')
    # Complete identity and evidence are verified before resource queries or CUDA.
    from .submission import identity as source_identity,snapshot as source_snapshot,runtime_identity
    from .fixtures import load_fixture
    manifest=source_identity(a.submission,a.entrypoint)
    profile=json.loads(a.profile.read_text())
    validate_gate(a,gpu_identity(manifest,runtime_identity(),profile,a.gpu_uuid))
    frozen=a.output.with_name(a.output.name+'-reviewed-source')
    manifest=source_snapshot(a.submission,frozen,a.entrypoint)
    fixture,_=load_fixture(a.fixture,json.loads(a.fixture_metadata.read_text()))
    result=evaluate_gpu(fixture,frozen,manifest,a)
    print(json.dumps({'execution_valid':result['execution_valid'],'correctness':result['correctness']}))
    return 0 if result['execution_valid'] else 1


if __name__=='__main__':raise SystemExit(main())
