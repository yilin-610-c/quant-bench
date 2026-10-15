"""M4 CPU fixture preparation, bounded allocated-GPU validation/comparison, summary."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid
import numpy as np
from .study_fixtures import profile, prepare_dataset
from .study_summary import valid_record, summarize
from .results import write_json, source_hash, environment
from .spec import ROOT, CONTRACT, POLICY, digest_json, digest_bytes
from .environment import same_gpu_uuid
from .resource_evidence import observe_boundary, evidence_entry


def kill_subtree(proc):
    try:os.kill(proc.pid,signal.SIGSTOP)
    except ProcessLookupError:return
    pairs=[tuple(map(int,r.split())) for r in subprocess.check_output(['ps','-eo','pid=,ppid='],text=True).splitlines()]
    owned={proc.pid}
    while True:
        children={pid for pid,parent in pairs if parent in owned}
        if children<=owned:break
        owned|=children
    for pid in owned:
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
    proc.wait()


def bounded_command(argv,directory,timeout,env):
    directory.mkdir(parents=True,exist_ok=True)
    write_json(directory/'command.json',{'argv':argv,'cwd':str(ROOT),
               'CUDA_VISIBLE_DEVICES':env['CUDA_VISIBLE_DEVICES'],'timeout_seconds':timeout})
    if timeout<=0:raise TimeoutError('Authorized deadline reached')
    with (directory/'stdout.log').open('w') as out,(directory/'stderr.log').open('w') as err:
        proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=out,stderr=err,start_new_session=True)
        status=Path(f'/proc/{proc.pid}/status')
        identity={'pid_in_supervisor_namespace':proc.pid,'started_utc':datetime.now(timezone.utc).isoformat(),'namespace_status':
            [line for line in status.read_text().splitlines() if line.startswith(('Name:','Pid:','NSpid:'))] if status.exists() else []}
        identity['supervisor_pid_namespace']=os.readlink('/proc/self/ns/pid')
        identity['host_boot_id']=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        write_json(directory/'process.json',identity)
        try:proc.wait(timeout=timeout)
        except BaseException as exc:
            kill_subtree(proc)
            write_json(directory/'process_exit.json',dict(identity,returncode=proc.returncode,
                       timed_out=isinstance(exc,subprocess.TimeoutExpired),reason=str(exc),finished_utc=datetime.now(timezone.utc).isoformat()))
            checkpoint=directory/'stage.json'
            if checkpoint.exists() and not (directory/'result.json').exists():
                r=json.loads(checkpoint.read_text())
                r['record_kind']='supervisor_failure_checkpoint'
                r['execution'].update(status='failed',failure_category='timeout' if isinstance(exc,subprocess.TimeoutExpired) else 'run_error',
                    reason=f'{type(exc).__name__} during '+str(r['execution'].get('last_stage')))
                r['diagnostics'].update(release_completed=False,release_attempted=None,
                    cleanup='supervisor killed owned process subtree; GPU context cleanup not inferred',worker_result_missing=True)
                write_json(directory/'result.json',r)
            raise
    write_json(directory/'process_exit.json',dict(identity,returncode=proc.returncode,timed_out=False,
               finished_utc=datetime.now(timezone.utc).isoformat()))
    if proc.returncode:raise RuntimeError(f'Child exited {proc.returncode}: {directory.name}; inspect raw stderr')


def process_guard(device_uuid,output):
    """Foreground worker-boundary check; no resource polling or reacquisition."""
    return observe_boundary(device_uuid,output)


def guarded_command(argv,directory,timeout,env,device_uuid):
    """Always observe the post-exit boundary, including timeout/failure paths."""
    directory.mkdir(parents=True,exist_ok=True)
    if not process_guard(device_uuid,directory/'gpu_processes_before.json'):
        raise RuntimeError('Resource status unavailable or nonidle before worker; no launch')
    try:
        bounded_command(argv,directory,timeout,env)
    finally:
        clear=process_guard(device_uuid,directory/'gpu_processes_after.json')
        path=directory/'result.json'
        if path.exists():
            record=json.loads(path.read_text())
            record.setdefault('study',{})['resource_status']='clear_at_worker_boundaries' if clear else 'nonidle_after_worker'
            names={'before':'gpu_processes_before.json','after':'gpu_processes_after.json','worker_exit':'process_exit.json'}
            record['study']['resource_evidence']={k:evidence_entry(directory/name) for k,name in names.items()
                                                   if (directory/name).exists()}
            write_json(path,record)
    if not clear:raise RuntimeError('Resource status unavailable or nonidle after worker; stop')


def idle_guard(device_uuid,output):
    """One check at a phase boundary; no waiting, allocation discovery or reselection."""
    info=subprocess.run(['nvidia-smi','-i',device_uuid,'--query-gpu=uuid,name,memory.used,utilization.gpu,driver_version',
                         '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    write_json(output,{'utc':datetime.now(timezone.utc).isoformat(),'gpu_stdout':info.stdout,'gpu_stderr':info.stderr,
                      'apps_stdout':apps.stdout,'apps_stderr':apps.stderr,'returncodes':[info.returncode,apps.returncode]})
    if info.returncode or apps.returncode:raise RuntimeError('GPU metadata unavailable; stop')
    rows=[line for line in info.stdout.splitlines() if line.strip()]
    if len(rows)!=1:raise RuntimeError('GPU metadata unparseable; stop')
    fields=[x.strip() for x in rows[0].split(',')]
    if len(fields)!=5 or not same_gpu_uuid(fields[0],device_uuid) or 'H100' not in fields[1]:raise RuntimeError('Wrong allocated device')
    if int(fields[2])>64 or int(fields[3])!=0:raise RuntimeError('Same allocated GPU not idle; stop without waiting')
    for line in apps.stdout.splitlines():
        if not line.strip():continue
        parts=[v.strip() for v in line.split(',')]
        if len(parts)!=2 or not parts[1].isdigit():raise RuntimeError('Compute metadata unparseable; stop')
        if same_gpu_uuid(parts[0],device_uuid):raise RuntimeError('Same allocated GPU occupied; stop')


def schedule(config):
    rng=np.random.default_rng(config['seed']);count=config['paired_blocks']
    if count!=6:raise ValueError('This study uses six counterbalanced paired blocks')
    names=config.get('candidates',['int8_online','int8_expanded'])
    if len(names)==3:
        import itertools
        orders=list(itertools.permutations(names))
        return [list(orders[int(i)]) for i in rng.permutation(6)]
    if names!=['int8_online','int8_expanded']:raise ValueError('Unsupported controlled study candidate set')
    forward=names;reverse=forward[::-1]
    return [forward if int(i)<3 else reverse for i in rng.permutation(6)]


def compare(args,config,deadline,env):
    index=json.loads((args.fixtures/'index.json').read_text())
    if index['profile_sha256']!=digest_json(config) or index['policy_sha256']!=digest_json(POLICY):
        raise RuntimeError('Prepared fixture profile/policy mismatch')
    write_json(args.output/'fixture_index.json',index)
    run_id=uuid.uuid4().hex
    selection=getattr(args,'weight_size','4096')
    items=[i for i in index['cases'] if selection=='all' or i['axes']['N']==i['axes']['K']==int(selection)]
    if not items:raise RuntimeError('Requested workload selection is empty')
    write_json(args.output/'run_identity.json',{'run_id':run_id,'weight_size':selection,
        'source_sha256':source_hash(),'profile_sha256':digest_json(config),'fixture_index_sha256':digest_bytes((args.fixtures/'index.json').read_bytes())})
    orders=schedule(config);planned=[];completed=[]
    for item in items:
        for block,order in enumerate(orders):
            for candidate in order:planned.append((item,block,order,candidate,'latency'))
        for candidate in config.get('candidates',['int8_online','int8_expanded']):
            planned.append((item,0,config.get('candidates',['int8_online','int8_expanded']),candidate,'memory'))
    write_json(args.output/'schedule.json',[{'name':i['name'],'block':b,'order':o,'candidate':c,'pass':p} for i,b,o,c,p in planned])
    try:
        for item,block,order,candidate,mode in planned:
            path=args.fixtures/item['path']
            if digest_bytes(path.read_bytes())!=item['sha256']:raise RuntimeError('Fixture content changed')
            name=f"{item['name']}-b{block}-{candidate}-{mode}"
            directory=args.output/'jobs'/name;directory.mkdir(parents=True,exist_ok=False)
            job={'id':uuid.uuid4().hex,'name':item['name'],'task':item['task'],'candidate':candidate,
                 'device':'cuda','measure':True,'directory':str(directory),'fixture_path':str(path),
                 'fixture_sha256':item['sha256'],'weight_sha256':item['weight_sha256'],
                 'calls':1,'axes':dict(item['axes'],G=128),'seed':item['seed'],'pair_id':item['pair_id'],
                 'oracle_verified':False,'assurance':item['assurance'],'study_profile':config,
                 'study_pass':mode,'block':block,'order':order,'pair_key':item['name']+f'-b{block}',
                 'gpu_uuid':args.device_uuid,'run_id':run_id}
            write_json(directory/'job.json',job)
            guarded_command([sys.executable,'-m','c1c2_prototype.study_worker',str(directory/'job.json')],
                            directory,min(120,deadline-time.monotonic()),env,args.device_uuid)
            record=json.loads((directory/'result.json').read_text())
            if not valid_record(record,directory):raise RuntimeError('Invalid measurement/correctness record; stop: '+name)
            observed=record['environment']['observed_gpu']
            if not same_gpu_uuid(observed['uuid'],args.device_uuid):raise RuntimeError('Actual GPU mismatch')
            from .study_telemetry import verify_controlled_telemetry
            calls=1+config['warmup']+(config['rounds']*config['iterations'] if mode=='latency' else 1)
            verify_controlled_telemetry(record,candidate,calls)
            if candidate=='triton_w4':
                assert record['diagnostics']['candidate_telemetry']['last_gemm']['prepare_kernel_match'],'Unexpected runtime recompile; warm compile profile not established'
            completed.append(name)
            write_json(args.output/'progress.json',{'completed':len(completed),'planned':len(planned),'last':name})
            print(len(completed), '/',len(planned),name,'valid',flush=True)
    finally:
        write_json(args.output/'execution_progress.json',{'completed':completed,'planned':len(planned),
                   'remaining':[f"{i['name']}-b{b}-{c}-{p}" for i,b,o,c,p in planned if f"{i['name']}-b{b}-{c}-{p}" not in completed]})
        summary=summarize(args.output)
    if not summary['execution_complete']:raise RuntimeError('Complete comparable measurement evidence not established')


def validate(args,deadline,env,config=None):
    config=profile() if config is None else config
    cmd=[sys.executable,'-m','c1c2_prototype','--device','cuda','--suite','smoke',
         '--candidate','torch','--output',str(args.output/'smoke')]
    for candidate in config.get('candidates',['int8_online','int8_expanded']):cmd+=['--candidate',candidate]
    guarded_command(cmd,args.output/'smoke_command',min(180,deadline-time.monotonic()),env,args.device_uuid)
    summaries=list((args.output/'smoke').glob('*/summary.json'))
    assert len(summaries)==1
    smoke=json.loads(summaries[0].read_text());assert smoke['H100_validated'] and smoke['records']==3*(1+len(config.get('candidates',['int8_online','int8_expanded'])))
    from .fixtures import group_witness
    from .runner import fixture_job, verified_expectations
    for cls in ['FailingOnline','FailingExpanded']:
        f=group_witness();directory=args.output/cls
        job=fixture_job(f,verified_expectations(f),'c1c2_prototype.milestone3_cases:'+cls,directory,'cuda')
        guarded_command([sys.executable,'-m','c1c2_prototype.worker',str(directory/'job.json')],
                        directory,min(120,deadline-time.monotonic()),env,args.device_uuid)
        r=json.loads((directory/'result.json').read_text())
        assert r['execution']['failure_category']=='run_error' and r['diagnostics']['release_completed']
        assert r['correctness']['status']=='not_measured'
    guarded_command([sys.executable,'-m','c1c2_prototype.study_probes','--execute-gpu',
         '--device-uuid',args.device_uuid,'--output',str(args.output/'probes')],args.output/'probes_command',
         min(120,deadline-time.monotonic()),env,args.device_uuid)
    assert json.loads((args.output/'probes/probe.json').read_text())['status']=='passed'
    if 'triton_w4' in config.get('candidates',[]):
        if not args.fixtures:raise RuntimeError('M5 instrument validation needs fixtures for explicit compiler-cache priming')
        directory=args.output/'compile_cache'
        guarded_command([sys.executable,'-m','c1c2_prototype.milestone5_cache_prepare','--execute-gpu',
            '--device-uuid',args.device_uuid,'--fixtures',str(args.fixtures),'--output',str(directory)],
            directory,min(120,deadline-time.monotonic()),env,args.device_uuid)
        assert json.loads((directory/'compile_cache.json').read_text())['status']=='passed'
    # Exercise the patched study worker itself before a large comparison. No deliberate GPU hang.
    from .study_fixtures import sampled_verification
    run_id=uuid.uuid4().hex
    for candidate in config.get('candidates',['int8_online','int8_expanded']):
        for mode in ['latency','memory']:
            f=group_witness();expected=verified_expectations(f)
            directory=args.output/'supervisor_smoke'/f'{candidate}-{mode}'
            job=fixture_job(f,expected,candidate,directory,'cuda',measure=True)
            job.update(study_profile=config,study_pass=mode,block=0,order=[candidate],pair_key=f.name,
                       gpu_uuid=args.device_uuid,run_id=run_id,assurance=sampled_verification(f,expected[0]))
            write_json(directory/'job.json',job)
            guarded_command([sys.executable,'-m','c1c2_prototype.study_worker',str(directory/'job.json')],
                            directory,min(120,deadline-time.monotonic()),env,args.device_uuid)
            assert valid_record(json.loads((directory/'result.json').read_text()),directory)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=['prepare-fixtures','correctness','validate-instruments','compare','summarize'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--fixtures',type=Path)
    p.add_argument('--comparison',type=Path,help='Retained raw input for CPU-only summary; never overwritten')
    p.add_argument('--execute-gpu',action='store_true');p.add_argument('--device-uuid')
    p.add_argument('--allocation-note');p.add_argument('--ledger',type=Path)
    p.add_argument('--profile',type=Path,help='Explicit study profile; default retains M4')
    p.add_argument('--weight-size',choices=['4096','8192','all'],default='4096',
                   help='Explicit comparison subset; 8192/all require the corresponding resource authorization')
    args=p.parse_args();args.output=args.output.resolve();config=profile(args.profile)
    if args.phase=='prepare-fixtures':prepare_dataset(args.output,config);return
    if args.phase=='summarize':
        if not args.comparison or args.output.exists():p.error('Summary requires --comparison and a NEW --output directory')
        summarize(args.comparison.resolve(),args.output);return
    if not args.execute_gpu:
        print('Prepared only; no GPU operation. Explicit execution/allocation arguments required.');return
    if not all([args.device_uuid,args.allocation_note,args.ledger]):p.error('Explicit UUID, allocation note and ledger required')
    if args.phase=='compare' and not args.fixtures:p.error('--fixtures required for compare')
    if args.fixtures:args.fixtures=args.fixtures.resolve()
    args.ledger=args.ledger.resolve();args.ledger.parent.mkdir(parents=True,exist_ok=True)
    ledger=json.loads(args.ledger.read_text()) if args.ledger.exists() else {
        'gpu_uuid':args.device_uuid,'max_seconds':1800,'used_seconds':0,'attempts':[]}
    if ledger['gpu_uuid']!=args.device_uuid or ledger['max_seconds']!=1800:raise RuntimeError('Budget resource identity mismatch')
    if any(a['status']=='running' for a in ledger['attempts']):
        raise RuntimeError('Unfinished budget attempt: usage must be audited before further GPU execution')
    identity=source_hash();profile_hash=digest_json(config)
    if 'triton_w4' in config.get('candidates',[]) and args.phase in ('validate-instruments','compare'):
        if not any(a['phase']=='correctness' and a['status']=='passed' and a['source_sha256']==identity
                   and a['profile_sha256']==profile_hash for a in ledger['attempts']):
            raise RuntimeError('Current compressed source/profile correctness must pass first')
    if args.phase=='compare' and not any(a['phase']=='validate-instruments' and a['status']=='passed'
            and a['source_sha256']==identity and a['profile_sha256']==profile_hash for a in ledger['attempts']):
        raise RuntimeError('Current source/profile instrumentation validation must pass first')
    args.output.mkdir(parents=True,exist_ok=False)
    idle_guard(args.device_uuid,args.output/'gpu_preflight.json')
    remaining=1800-ledger['used_seconds']
    spent_phase_a=sum(a.get('process_wall_seconds',0) for a in ledger['attempts'] if a['phase']=='validate-instruments')
    cap=min(300-spent_phase_a,remaining) if args.phase=='validate-instruments' else remaining
    if args.phase=='correctness':
        spent=sum(a.get('process_wall_seconds',0) for a in ledger['attempts'] if a['phase']=='correctness')
        cap=min(900-spent,remaining)
    if cap<=0:raise TimeoutError('Authorized GPU budget exhausted')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.device_uuid,PYTHONPATH=str(ROOT/'src'),
             PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    os.environ['CUDA_VISIBLE_DEVICES']=args.device_uuid  # parent remains CPU-only
    attempt={'phase':args.phase,'status':'running','source_sha256':identity,'profile_sha256':profile_hash,
             'contract_sha256':digest_bytes(CONTRACT.read_bytes()),'allocation_note':args.allocation_note,
             'started_utc':datetime.now(timezone.utc).isoformat(),'environment':environment('cuda')}
    ledger['attempts'].append(attempt);write_json(args.ledger,ledger)
    # Reserve cleanup/ledger/CPU summary time inside the authorized process budget.
    # A final two-query resource observation can take 20 s. Preserve it on timeout.
    started=time.monotonic();deadline=started+cap-30
    try:
        if args.phase=='correctness':
            from .milestone5_validation import correctness
            correctness(args,deadline,env)
        elif args.phase=='validate-instruments':validate(args,deadline,env,config)
        else:compare(args,config,deadline,env)
        attempt['status']='passed'
    except BaseException as exc:
        attempt.update(status='failed',reason=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        raise
    finally:
        elapsed=time.monotonic()-started;ledger['used_seconds']+=elapsed
        attempt.update(process_wall_seconds=elapsed,finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(args.ledger,ledger);write_json(args.output/'phase_result.json',attempt)


if __name__=='__main__':main()
