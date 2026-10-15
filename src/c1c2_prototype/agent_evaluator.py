"""Trusted parent for bounded local CPU submissions, not the legacy study runner."""
import json
import os
from pathlib import Path
import sys
import time
import uuid
import numpy as np
from . import isolation
from .agent_protocol import binding, feedback
from .fixtures import validate_fixture,save_fixture
from .runner import verified_expectations
from .results import compare_output, source_hash, write_json
from .spec import PACKAGE, ROOT, buffer_hash, digest_bytes, digest_json
from .submission import verify_snapshot, runtime_identity, evaluator_identity, compiled_inventory
from .verdict import case_verdict


class Buffers:
    """Parent pins file descriptors. Child unlink/symlink/truncate cannot redirect reads.

    No parent mmap: untrusted truncation must produce a protocol rejection, not SIGBUS.
    """
    def __init__(self,path):self.path=Path(path);self.entries={}
    def put(self,name,value):
        if not isinstance(value,np.ndarray) or not value.flags.c_contiguous:raise ValueError('dense arrays required')
        if name not in self.entries:
            file=self.path/(name+'.bin')
            fd=os.open(file,os.O_CREAT|os.O_EXCL|os.O_RDWR,0o600)
            self.entries[name]=(fd,value.shape,value.dtype,value.nbytes,file.name)
        fd,shape,dtype,size,_=self.entries[name]
        if shape!=value.shape or dtype!=value.dtype:raise ValueError('same-buffer calls need fixed shape/dtype')
        os.ftruncate(fd,size)
        raw=value.tobytes();offset=0
        while offset<len(raw):offset+=os.pwrite(fd,raw[offset:],offset)
        return self.description(name)
    def description(self,name):
        _,shape,dtype,_,file=self.entries[name]
        return {'file':file,'shape':list(shape),'dtype':dtype.str}
    def get(self,name):
        fd,shape,dtype,size,_=self.entries[name]
        if os.fstat(fd).st_size!=size:raise isolation.ProtocolError('shared buffer length changed')
        raw=os.pread(fd,size,0)
        if len(raw)!=size:raise isolation.ProtocolError('truncated shared output')
        return np.frombuffer(raw,dtype=dtype).reshape(shape).copy()
    def hashes(self,names):return {k:buffer_hash(self.get(k)) for k in names}
    def close(self):
        for fd,*_ in self.entries.values():os.close(fd)


def evaluate(fixture,snapshot,manifest,req,output,*,runtime=None,timeout=15,budget=None,admission=None):
    """No child-supplied verdict, fixture file, expected data or performance enters authority."""
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    # Validate trust-owned inputs/oracle before reserving a candidate evaluation.
    validate_fixture(fixture);targets=verified_expectations(fixture)
    verify_snapshot(snapshot,manifest)
    env=runtime_identity();runtime=runtime or sys.prefix
    if Path(runtime).resolve()!=Path(sys.prefix).resolve():raise ValueError('runtime must match recorded trusted interpreter')
    from .agent_protocol import request
    recomputed=request(req['trajectory_id'],req['attempt_id'],fixture.task,manifest['sha256'],env['sha256'],evaluator_identity(),req['final'])
    if req!=recomputed:raise ValueError('request/evaluation identity mismatch')
    if budget:timeout=min(timeout,budget.reserve(req)['max_worker_seconds'])
    record={'version':'cpu-evaluation-v2','producer':'trusted_parent','binding':binding(req),
            'request':req,'environment':env,'submission':manifest,'mode':'CPU_ONLY',
            'execution_valid':False,'correctness':'not_measured','failure_category':None,'cases':[],
            'release_reported':False,'gpu':{'status':'not_measured','value':None,'reason':'not executed'},
            'events':[],'compiled_artifacts':{'status':'not_measured','value':None},
            'immutability_scope':'parent-pinned input bytes before/after each run; no during-call proof',
            'telemetry_trust':'child status/release/pointers untrusted; exit observed by parent'}
    write_json(out/'request.json',req);write_json(out/'environment.json',env)
    save_fixture(out/'trusted-fixture.npz',fixture,targets)
    record['trusted_fixture_sha256']=digest_bytes((out/'trusted-fixture.npz').read_bytes())
    public=out/'public';public.mkdir();(public/'api.py').write_bytes((ROOT/'pilot/api.py').read_bytes())
    data=out/'worker-data';data.mkdir();buffers=Buffers(data);worker=None
    token=digest_json({'request':req,'nonce':uuid.uuid4().hex})
    start=time.monotonic();actuals={}
    def event(name):
        record['events'].append({'name':name,'monotonic':time.monotonic()})
        write_json(out/'checkpoint.json',record)
    try:
        wdesc={k:buffers.put('W_'+k,v) for k,v in fixture.weight.arrays().items()}
        wnames=['W_'+k for k in fixture.weight.arrays()];wbefore=buffers.hashes(wnames)
        args=isolation.command(runtime,snapshot,public,data,PACKAGE/'isolated_bootstrap.py')
        event('reservation_persisted_before_worker')
        worker=isolation.Worker(args,out/'worker.stderr.log',timeout=timeout)
        record['invocation']={'argv':worker.process.args,'pid':worker.process.pid,
                              'cwd':str(Path.cwd()),'environment':'cleared by bubblewrap; no inherited credentials'}
        event('worker_started_without_activation')
        worker.send({'kind':'prepare','token':token,'entrypoint':manifest['entrypoint'],'task':fixture.task,
                     'weight':wdesc,'static_spec':{'M':targets[0].shape[0],'N':fixture.weight.n,'K':fixture.weight.k,'G':128}})
        message=worker.receive(token)
        if message.get('status')!='prepared':
            record['failure_category']='build_error';raise RuntimeError('fixed preparation status rejected')
        event('prepare_completed')
        if buffers.hashes(wnames)!=wbefore:
            record.update(failure_category='input_mutation',correctness='fail')
            raise RuntimeError('prepare mutated canonical inputs')
        for i,(values,target) in enumerate(zip(fixture.calls,targets,strict=True)):
            # Only this call now exists in worker-visible data. Future values never mounted.
            desc={k:buffers.put(k,v) for k,v in values.items()}
            ydesc=buffers.put('Y',np.full(target.shape,np.nan,dtype=np.float32))
            names=wnames+list(values);before=buffers.hashes(names)
            event('activation_delivered_'+str(i))
            worker.send({'kind':'run','token':token,'call_index':i,'inputs':desc,'output':ydesc})
            message=worker.receive(token)
            if message.get('status')!='output' or message.get('call_index')!=i:
                record['failure_category']='run_error';raise RuntimeError('run status rejected')
            actual=buffers.get('Y');actuals['call_'+str(i)]=actual
            after=buffers.hashes(names)
            mutations=[k for k in names if before[k]!=after[k]]
            check=case_verdict(compare_output(actual,target),mutations)
            check.update(call_index=i,buffer_identities_reported=message.get('buffer_identities'),
                         identities_trust='untrusted worker report; parent reuses same pinned files')
            record['cases'].append(check)
            if not check['passed']:
                record.update(correctness='fail',failure_category=check['failure_category']);break
        else:record['correctness']='pass'
        worker.send({'kind':'release','token':token})
        release=worker.receive(token)
        record['release_reported']=release.get('status')=='released'
        if not record['release_reported']:record['failure_category']='release_error'
        if buffers.hashes(wnames+list(fixture.calls[-1]))!=after:
            record.update(failure_category='input_mutation',correctness='fail')
        event('release_response')
    except TimeoutError:record['failure_category']='timeout'
    except isolation.IsolationUnavailable:record['failure_category']='isolation_unavailable'
    except isolation.ProtocolError:record['failure_category']='protocol_error'
    except (OSError,RuntimeError,ValueError):
        record['failure_category']=record['failure_category'] or 'protocol_error'
    finally:
        if worker:
            record['process']=worker.close()
            if record['process']['timeout']:record['failure_category']='timeout'
            if record['process']['unexpected_trailing_data']:
                record['failure_category']=record['failure_category'] or 'protocol_error'
            if record['process']['returncode']!=0:
                record['failure_category']=record['failure_category'] or 'run_error'
            if record['process']['live_observed_descendants_after_cleanup']:
                record['failure_category']=record['failure_category'] or 'run_error'
            if not record['process']['output_pipe_closed']:
                record['failure_category']=record['failure_category'] or 'protocol_error'
        buffers.close()
        if (data/'compiled').exists():
            try:
                record['compiled_artifacts']=dict(compiled_inventory(data/'compiled'),binding=binding(req))
            except ValueError:
                record['compiled_artifacts']={'status':'invalid','value':None,'reason':'unsafe artifact entries'}
                record['failure_category']=record['failure_category'] or 'protocol_error'
        try:verify_snapshot(snapshot,manifest)
        except ValueError:record['failure_category']='invalid_submission'
        record['cpu_parent_wall_seconds']=time.monotonic()-start
        process=record.get('process',{})
        record['execution_valid']=(record['failure_category'] is None and record['release_reported']
            and process.get('returncode')==0 and not process.get('timeout')
            and len(record['cases'])==len(targets))
        record['cases_completed']=len(record['cases'])
        record['cases_passed']=sum(c['passed'] for c in record['cases'])
        if actuals:np.savez(out/'actual_outputs.npz',**actuals)
        write_json(out/'result.json',record)
        sanitized=feedback(record,req,admission);write_json(out/'feedback.json',sanitized)
        if budget:
            budget.settle(req['attempt_id'],cpu_wall=process.get('wall_seconds',record['cpu_parent_wall_seconds']),
                          outcome=record['failure_category'] or 'pass',gpu_wall=0,
                          selectable=record['execution_valid'] and record['correctness']=='pass')
    return record,sanitized
