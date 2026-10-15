"""Versioned provider-neutral requests, identity-bound parent feedback and budget."""
import fcntl
import json
import math
import os
from pathlib import Path
import time
from contextlib import contextmanager
from .spec import CONTRACT, POLICY, digest_bytes, digest_json
from .results import write_json

VERSION = 'agent-evaluation-v2'
BINDINGS = ('trajectory_id','attempt_id','task','submission_sha256','contract_sha256',
            'policy_sha256','evaluation_sha256')


def request(trajectory, attempt, task, source, environment, evaluator, final=False):
    if task not in ('C1','C2') or not all(isinstance(x,str) and x for x in (trajectory,attempt)):
        raise ValueError('invalid request identity')
    evaluation = digest_json({'source':source,'environment':environment,'evaluator':evaluator,
                              'protocol':VERSION})
    return {'version':VERSION,'trajectory_id':trajectory,'attempt_id':attempt,'task':task,
            'submission_sha256':source,'evaluation_sha256':evaluation,
            'contract_sha256':digest_bytes(CONTRACT.read_bytes()), 'policy_sha256':digest_json(POLICY),
            'final':bool(final)}


def binding(value):
    return {key:value[key] for key in BINDINGS}


def feedback(parent, expected, admission=None):
    """Called by trusted parent only. A child message is never passed here."""
    bound = binding(expected)
    if parent.get('producer')!='trusted_parent' or parent.get('binding')!=bound:
        raise ValueError('feedback/result identity mismatch')
    allowed = {'incorrect_numerical','incorrect_shape','incorrect_dtype','input_mutation',
               'build_error','run_error','release_error','timeout','protocol_error',
               'isolation_unavailable','invalid_submission','budget_exhausted',None}
    category=parent.get('failure_category')
    category=category if category in allowed else 'candidate_error'
    status=(admission.get('status') if admission and admission.get('binding')==bound
            and admission.get('evidence_sha256') else 'unknown')
    if status not in ('passed_review','failed_review'):status='unknown'
    checks=parent.get('cases',[])
    out={'version':VERSION,'binding':bound,'correctness':parent.get('correctness','not_measured'),
         'failure_category':category, 'compressed_admission':status,
         'max_ulps':None,'max_absolute_error':None,
         'execution_valid':parent.get('execution_valid') is True,
         'metrics':{k:{'status':'not_measured','value':None} for k in
                    ('gpu_flow_ms','allocator_transient_bytes','tokens','cost','energy')}}
    for key in ('max_ulps','max_absolute_error'):
        values=[c.get('numerical',c).get(key) for c in checks]
        values=[v for v in values if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0]
        if values:out[key]=max(values)
    # CPU validation does not qualify unknown candidates for GPU performance feedback.
    return out


class Budget:
    """Parent-owned atomic ledger. Reservation precedes any import/build/worker."""
    def __init__(self,path,trajectory,clock=time.monotonic):
        self.path=Path(path);self.trajectory=trajectory;self.clock=clock
        self.path.parent.mkdir(parents=True,exist_ok=True)

    @contextmanager
    def locked(self):
        with self.path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            now=self.clock()
            if self.path.exists():data=json.loads(self.path.read_text())
            else:data={'version':VERSION,'trajectory_id':self.trajectory,'started':now,
                       'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'attempts':[]}
            if data['trajectory_id']!=self.trajectory or data['boot_id']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip() or now<data['started']:
                raise ValueError('ledger clock/trajectory identity unavailable; refuse reset')
            yield data,now
            write_json(self.path,data)
            # Persist before returning authorization to caller.
            with self.path.open('rb') as stream:os.fsync(stream.fileno())
            fd=os.open(self.path.parent,os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)

    def reserve(self,req,simulated_gpu_seconds=0):
        with self.locked() as (data,now):
            attempts=data['attempts'];final=req['final'];elapsed=now-data['started']
            if req['trajectory_id']!=self.trajectory or any(a['request']['attempt_id']==req['attempt_id'] for a in attempts):
                raise ValueError('duplicate or mismatched request')
            if any(a['status']=='reserved' or a.get('gpu_worker_wall_seconds') is None for a in attempts):
                raise ValueError('unsettled usage blocks subsequent requests')
            if any(a['request']['final'] for a in attempts):raise ValueError('final slot already consumed')
            if len(attempts)>=(8 if final else 7) or elapsed>=(1800 if final else 1680):
                raise ValueError('request/search budget exhausted')
            if final and not any(a['request']['submission_sha256']==req['submission_sha256']
                                 and a.get('selectable') is True for a in attempts):
                raise ValueError('final must revalidate an unchanged selected source')
            used=sum(a['gpu_worker_wall_seconds'] for a in attempts)
            # This CPU prototype records simulated GPU allowance separately from actual usage.
            available=min(120, (600 if final else 480)-used, (1800 if final else 1680)-elapsed)
            if available<=0 or not math.isfinite(simulated_gpu_seconds) or simulated_gpu_seconds<0 or simulated_gpu_seconds>available:
                raise ValueError('GPU/search reserve exhausted')
            entry={'request':req,'status':'reserved','reserved_at':now,'max_worker_seconds':available,
                   'gpu_worker_wall_seconds':None,'actual_cpu_worker_wall_seconds':None,
                   'simulated_gpu_budget_seconds':simulated_gpu_seconds}
            attempts.append(entry)
            return dict(entry)

    def start(self):
        with self.locked() as (data,now):
            return {'trajectory_id':self.trajectory,'started':data['started']}

    def settle(self,attempt,*,cpu_wall,gpu_wall=0,outcome,selectable=False):
        if any(not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 for x in (cpu_wall,gpu_wall)):
            raise ValueError('unknown usage remains unsettled')
        with self.locked() as (data,now):
            entry=next(a for a in data['attempts'] if a['request']['attempt_id']==attempt)
            if entry['status']!='reserved':raise ValueError('already settled')
            entry.update(status='settled',settled_at=now,actual_cpu_worker_wall_seconds=cpu_wall,
                         gpu_worker_wall_seconds=gpu_wall,outcome=outcome,selectable=bool(selectable))


def readiness(receipts,scope):
    """Local receipts certify only tested CPU scope, never global pilot readiness."""
    required=('isolation','inputs_only','budget','feedback')
    verified=[]
    scoped=(isinstance(scope,dict) and all(isinstance(scope.get(k),str) and scope[k]
              for k in ('kind','environment_sha256','evaluator_sha256')))
    for kind in required:
        item=receipts.get(kind,{})
        if not isinstance(item,dict):continue
        path=item.get('path')
        if not path:continue
        path=Path(path)
        try:
            raw=path.read_bytes();value=json.loads(raw)
            evidence=value.get('evidence',[])
            backed=bool(evidence) and all(Path(e['path']).is_file() and
                digest_bytes(Path(e['path']).read_bytes())==e['sha256'] for e in evidence)
            if scoped and backed and digest_bytes(raw)==item.get('sha256') and value.get('scope')==scope and value.get('status')=='pass':verified.append(kind)
        except (OSError,ValueError,TypeError,KeyError):pass
    return {'ready':False,'local_cpu_scope_validated':len(verified)==len(required),
            'verified':verified,'scope':scope,'not_validated':['H100 isolation','GPU accounting',
              'unknown-candidate stream eligibility','real model integration'],
            'reason':'receipts are operator evidence, not independent global attestation'}
