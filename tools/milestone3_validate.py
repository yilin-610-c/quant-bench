"""One allocated GPU, bounded foreground validation. No allocation discovery/polling."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def terminate_ours(proc):
    """Workers start new sessions; kill only the supervised process subtree."""
    try:os.kill(proc.pid,signal.SIGSTOP)
    except ProcessLookupError:return
    rows=subprocess.check_output(['ps','-eo','pid=,ppid='],text=True).splitlines()
    pairs=[tuple(map(int,row.split())) for row in rows]
    owned={proc.pid}
    while True:
        more={pid for pid,ppid in pairs if ppid in owned}
        if more<=owned:break
        owned|=more
    for pid in owned-{proc.pid}:
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
    try:os.killpg(proc.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    proc.wait()


def run_command(command,output,name,timeout,env):
    write(output/(name+'_command.json'),{'argv':command,'cwd':os.getcwd(),
          'CUDA_VISIBLE_DEVICES':env['CUDA_VISIBLE_DEVICES']})
    start=time.monotonic()
    with (output/(name+'.stdout.log')).open('w') as stdout,(output/(name+'.stderr.log')).open('w') as stderr:
        proc=subprocess.Popen(command,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
        try:
            while proc.poll() is None:
                if time.monotonic()-start>=timeout:raise TimeoutError(name+' timed out')
                time.sleep(.2)
        except BaseException:
            terminate_ours(proc)
            raise
    if proc.returncode:raise RuntimeError(f'{name} exited {proc.returncode}; see raw logs')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['probe','candidates'],required=True)
    parser.add_argument('--execute-gpu',action='store_true')
    parser.add_argument('--device-uuid')
    parser.add_argument('--allocation-note')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--ledger',type=Path)
    args=parser.parse_args()
    if not args.execute_gpu:
        print('Prepared only; no GPU operation.');return
    if not all([args.device_uuid,args.allocation_note,args.output,args.ledger]):
        parser.error('Explicit device UUID, allocation note, output and budget ledger are required')
    args.output=args.output.resolve();args.ledger=args.ledger.resolve()
    ledger=json.loads(args.ledger.read_text()) if args.ledger.exists() else {
        'gpu_uuid':args.device_uuid,'max_seconds':1800,'used_seconds':0,'attempts':[]}
    if ledger['gpu_uuid']!=args.device_uuid or ledger['max_seconds']!=1800:
        raise RuntimeError('Ledger resource identity mismatch')
    remaining=ledger['max_seconds']-ledger['used_seconds']
    if remaining<10:raise TimeoutError('Authorized GPU budget exhausted')
    if args.phase=='candidates' and not any(a['phase']=='probe' and a['status']=='passed' for a in ledger['attempts']):
        raise RuntimeError('Successful hardware probe on this allocated device is required first')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.device_uuid,PYTHONDONTWRITEBYTECODE='1',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    # Source checkout is explicit; no editable install into the HPC environment.
    from c1c2_prototype.spec import ROOT,CONTRACT,digest_bytes
    from c1c2_prototype.results import source_hash,environment
    env['PYTHONPATH']=str(ROOT/'src')
    args.output.mkdir(parents=True,exist_ok=True)
    attempt={'phase':args.phase,'started_epoch':time.time(),'status':'running',
             'source_sha256':source_hash(),'contract_sha256':digest_bytes(CONTRACT.read_bytes()),
             'allocation_note':args.allocation_note,'environment':environment('cuda')}
    ledger['attempts'].append(attempt)
    write(args.ledger,ledger)
    started=time.monotonic()
    try:
        if args.phase=='probe':
            run_command([sys.executable,'-m','c1c2_prototype','--device','cuda','--suite','smoke',
                         '--candidate','torch','--output',str(args.output/'smoke')],
                        args.output,'smoke',min(420,remaining),env)
            run_command([sys.executable,str(ROOT/'tools/h100_readiness_probe.py'),'--execute-gpu',
                         '--device-uuid',args.device_uuid,'--allocation-note',args.allocation_note,
                         '--output',str(args.output/'probe.json')],args.output,'probe',
                        min(360,remaining-(time.monotonic()-started)),env)
        else:
            run_command([sys.executable,str(ROOT/'tools/milestone3_candidate_suite.py'),'--execute-gpu',
                         '--device-uuid',args.device_uuid,'--output',str(args.output/'candidates')],
                        args.output,'candidates',remaining,env)
        attempt['status']='passed'
    except BaseException as exc:
        attempt.update(status='failed',reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        elapsed=time.monotonic()-started
        attempt.update(finished_epoch=time.time(),gpu_validation_process_wall_seconds=elapsed)
        ledger['used_seconds']+=elapsed
        write(args.ledger,ledger)
        write(args.output/'phase_summary.json',attempt)


if __name__=='__main__':main()
