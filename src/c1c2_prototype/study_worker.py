"""One isolated M4 strategy/pass. Latency and memory are never co-instrumented."""
import json
from pathlib import Path
import time
import traceback
import numpy as np
from .candidates import load_candidate
from .fixtures import load_fixture, validate_fixture
from .measurement import FlowTimer, allocation_phase, synchronize, inventory_metric, controlled_stream
from .worker import stage_weight, update_inputs, output_buffer, snapshot, cpu_array
from .results import new_record, write_json, compare_output, add_artifact
from .spec import digest_bytes, digest_json, measured, UnsupportedBackend
from .environment import inspect_environment, same_gpu_uuid
from .verdict import case_verdict


class CheckFailure(RuntimeError):
    def __init__(self, category, message):
        self.category=category
        super().__init__(message)


def initialize_backend(device, expected_uuid=None, checkpoint=None):
    """Explicit excluded harness initialization, not a hidden candidate warmup."""
    import torch
    torch.set_num_threads(1)
    if device!='cuda':return None
    checkpoint=(lambda name:None) if checkpoint is None else checkpoint
    checkpoint('cuda_init')
    torch.cuda.init()
    checkpoint('device_identity')
    props=torch.cuda.get_device_properties(0)
    if torch.cuda.device_count()!=1 or 'H100' not in props.name or not same_gpu_uuid(str(props.uuid),expected_uuid):
        raise RuntimeError('Allocated H100 identity/visibility mismatch')
    checkpoint('INT8_backend_priming')
    a=torch.zeros((32,128),dtype=torch.int8,device='cuda')
    b=torch.zeros((128,8),dtype=torch.int8,device='cuda')
    torch._int_mm(a,b)
    checkpoint('FP64_priming')
    torch.ones(1,dtype=torch.float64,device='cuda').mul_(2)
    checkpoint('backend_completion_sync')
    torch.cuda.synchronize()
    return {'name':props.name,'uuid':str(props.uuid),'total_memory':props.total_memory,
            'capability':[props.major,props.minor],'torch_version':torch.__version__,
            'torch_git_version':torch.version.git_version,'cuda_build':torch.version.cuda,
            'allocator_backend':torch.cuda.get_allocator_backend()}


def execute_study_job(job):
    directory=Path(job['directory']);directory.mkdir(parents=True,exist_ok=True)
    record=new_record(job);config=job['study_profile'];mode=job['study_pass']
    record['record_kind']='measurement_study'
    record['protocol'].update(measure_requested=True,measurement_profile=config,
        sha256=digest_json({'policy':record['protocol']['policy'],'profile':config}),
        profile_sha256=digest_json(config))
    record['workload']['recipe_version']='m4-existing-PCG64-random-pair-v1'
    record['study']={'pass':mode,'block':job['block'],'order':job['order'],'pair_key':job['pair_key'],
                     'run_id':job.get('run_id')}
    record['correctness'].update(assurance=job['assurance'],independent_expectations=False,
        cases_planned=(1+config['rounds'] if mode=='latency' else 3))
    record['timings']={};record['samples']=[];record['memory_observations']={}
    candidate=ctx=None;outputs={};stage='input_validation'

    def phase(name):
        nonlocal stage
        stage=name;record['execution']['last_stage']=name
        record['diagnostics'].setdefault('stage_history',[]).append(name)
        write_json(directory/'stage.json',record)

    def check(name,y,target,w,buffers,before,verify_inputs=True):
        actual=cpu_array(y);outputs[name]=actual
        numerical=compare_output(actual,target)
        snapshot_after=snapshot(w,buffers) if verify_inputs else None
        mutations=([k for k,v in before.items() if snapshot_after.get(k)!=v]
                   if snapshot_after is not None else None)
        result=case_verdict(numerical,mutations,scope=(
            'series boundary snapshot; not proof of every intermediate invocation' if verify_inputs
            else 'not checked at this boundary; deferred series snapshot'))
        result['label']=name
        record['correctness']['cases'].append(result)
        record['correctness']['cases_completed']+=1
        record['correctness']['cases_passed']+=int(result['passed'])
        if not result['passed']:raise CheckFailure(result['failure_category'],name+' output rejected by unchanged gate')

    try:
        phase('input_validation')
        assert digest_bytes(Path(job['fixture_path']).read_bytes())==job['fixture_sha256'],'fixture hash mismatch'
        fixture,expected=load_fixture(job['fixture_path'],job);validate_fixture(fixture)
        target=expected[0]
        assert target.dtype==np.float32 and np.isfinite(target).all()
        phase('environment_initialization')
        start=time.perf_counter_ns()
        record['environment']['observed_gpu']=initialize_backend(job['device'],job.get('gpu_uuid'),
            checkpoint=lambda name:phase('environment_initialization/'+name))
        record['diagnostics']['excluded_environment_initialization_wall_ms']=(time.perf_counter_ns()-start)/1e6
        phase('load_build')
        start=time.perf_counter_ns();candidate=load_candidate(job['candidate'],job['device'])
        record['metrics']['build_load_wall']=measured((time.perf_counter_ns()-start)/1e6,'ms',{'scope':'candidate load only; initialization excluded'})
        record['environment']['import_provenance']=inspect_environment()
        phase('harness_staging')
        start=time.perf_counter_ns()
        w=stage_weight(candidate,fixture.weight)
        buffers=update_inputs(candidate,None,fixture.calls[0]);y=output_buffer(candidate,target.shape)
        synchronize(candidate)
        record['diagnostics']['excluded_staging_and_output_allocation_wall_ms']=(time.perf_counter_ns()-start)/1e6
        before=snapshot(w,buffers)
        record['metrics']['canonical_weight_bytes']=measured(sum(v.nbytes for v in fixture.weight.arrays().values()),'bytes',{'id':'canonical_nbytes'})
        if mode=='latency':
            timer=FlowTimer(candidate, trusted_stream_boundary=controlled_stream(candidate))
            phase('prepare')
            ctx,sample=timer.call(lambda:candidate.prepare(w,job['axes']))
            record['timings']['prepare']=sample
        else:
            phase('memory_prepare')
            ctx,memory=allocation_phase(candidate,lambda:candidate.prepare(w,job['axes']))
            record['memory_observations']['prepare']=memory
        if snapshot(w,buffers)!=before:raise CheckFailure('input_mutation','prepare changed input')
        key='persistent_extra_device_bytes' if job['device']=='cuda' else 'host_persistent_bytes'
        record['metrics'][key]=inventory_metric(ctx,job['device'],canonical=w.arrays())
        phase('first_run')
        if mode=='latency':
            _,sample=timer.call(lambda:candidate.run(ctx,fixture.task,buffers,y))
            record['timings']['first_run']=sample
        else:
            _,memory=allocation_phase(candidate,lambda:candidate.run(ctx,fixture.task,buffers,y))
            record['memory_observations']['first_run']=memory
        record['lifecycle']['observed_reuse_count']=1
        check('first',y,target,w,buffers,before)
        phase('warmup')
        for _ in range(config['warmup']):
            candidate.run(ctx,fixture.task,buffers,y);synchronize(candidate)
            record['lifecycle']['observed_reuse_count']+=1
        if mode=='latency':
            for trial in range(config['rounds']):
                phase('steady_round_'+str(trial))
                for iteration in range(config['iterations']):
                    _,sample=timer.call(lambda:candidate.run(ctx,fixture.task,buffers,y))
                    record['samples'].append(dict(sample,round=trial,iteration=iteration))
                    record['lifecycle']['observed_reuse_count']+=1
                # Full input D2H/hash would warm W4 and perturb B between rounds.
                # Only output checks between rounds; input hashes enclose the full series.
                check('steady_'+str(trial),y,target,w,buffers,before,verify_inputs=trial==config['rounds']-1)
        else:
            check('warmup',y,target,w,buffers,before)
            phase('memory_steady')
            _,memory=allocation_phase(candidate,lambda:candidate.run(ctx,fixture.task,buffers,y))
            record['memory_observations']['steady_run']=memory
            record['lifecycle']['observed_reuse_count']+=1
            check('steady',y,target,w,buffers,before)
        record['correctness']['status']='pass'
        record['execution'].update(status='completed',failure_category=None,reason=None)
        if mode=='latency':
            for name in ['prepare','first_run']:
                sample=record['timings'][name]
                wall_key='prepare_wall' if name=='prepare' else 'first_run'
                record['metrics'][wall_key]=measured(sample['wall_ms'],'ms',{'id':'synchronized_wall','scope':name})
                if sample['gpu_ms'] is not None:
                    record['metrics']['prepare_gpu' if name=='prepare' else 'first_run_gpu']=measured(sample['gpu_ms'],'ms',{'id':'primed_cuda_events','scope':name})
            for field,metric_key in [('wall_ms','run_wall'),('gpu_ms','run_gpu_flow')]:
                values=[s[field] for s in record['samples'] if s[field] is not None]
                if values:record['metrics'][metric_key]=measured(float(np.median(values)),'ms',{'id':field,'scope':'complete run','statistic':'median','samples':len(values)})
    except Exception as exc:
        traceback.print_exc()
        category=(exc.category if isinstance(exc,CheckFailure) else 'unsupported_backend' if isinstance(exc,UnsupportedBackend)
                  else 'environment_error' if stage.startswith('environment_initialization') else 'invalid_input' if stage=='input_validation' else 'run_error')
        record['execution'].update(status='failed',failure_category=category,reason=f'{type(exc).__name__}: {exc}')
        if isinstance(exc,CheckFailure):record['correctness']['status']='fail'
    finally:
        record['diagnostics']['release_attempted']=candidate is not None
        if candidate is not None:
            saver=getattr(candidate,'save_artifacts',None)
            if callable(saver):
                try:
                    for path in saver(directory):add_artifact(record,path,'compiled_kernel')
                except Exception as exc:
                    record['diagnostics']['compiled_artifact_error']=str(exc)
            diagnostic=getattr(candidate,'diagnostics',None)
            if callable(diagnostic):
                try:record['diagnostics']['candidate_telemetry']=diagnostic()
                except Exception as exc:record['diagnostics']['telemetry_error']=str(exc)
            try:
                candidate.release(ctx);synchronize(candidate)
                record['diagnostics']['release_completed']=True
            except Exception as exc:
                record['diagnostics']['release_completed']=False
                record['execution'].update(status='failed',failure_category='run_error',reason='release failed: '+str(exc))
        if outputs:np.savez(directory/'actual_outputs.npz',**outputs)
        for filename,role in [('actual_outputs.npz','actual_outputs'),('job.json','actual_invocation')]:
            add_artifact(record,directory/filename,role)
        write_json(directory/'result.json',record)
    return record


if __name__=='__main__':
    import sys
    result=execute_study_job(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps({'execution':result['execution'],'correctness':result['correctness']['status']}),flush=True)
    sys.exit(0 if result['execution']['status']=='completed' else 1)
