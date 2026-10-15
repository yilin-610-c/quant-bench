"""Correctness gate under the existing source/profile/budget supervisor."""
import json
import sys
import time
from .milestone5_cases import correctness_cases
from .runner import fixture_job,verified_expectations
from .measurement_study import guarded_command
from .results import write_json
from .summary import output_valid
from .environment import same_gpu_uuid
from .study_telemetry import verify_controlled_telemetry


def correctness(args,deadline,env):
    records=[]
    for i,f in enumerate(correctness_cases()):
        directory=args.output/'jobs'/f'{i:03d}-{f.name}'
        # Independent oracle disagreement stops before GPU candidate execution.
        job=fixture_job(f,verified_expectations(f),'triton_w4',directory,'cuda',False)
        guarded_command([sys.executable,'-m','c1c2_prototype.worker',str(directory/'job.json')],directory,
                        min(120,deadline-time.monotonic()),env,args.device_uuid)
        r=json.loads((directory/'result.json').read_text())
        assert output_valid(r) and r['diagnostics']['release_completed']
        assert same_gpu_uuid(r['environment']['observed_gpu']['uuid'],args.device_uuid)
        verify_controlled_telemetry(r,'triton_w4',len(f.calls))
        assert r['metrics']['persistent_extra_device_bytes']['value']==0,'unexpected owned context tensor'
        records.append({'case':f.name,'task':f.task,'calls':len(f.calls),'record_id':r['record_id']})
        write_json(args.output/'progress.json',{'completed':records})
        print(f.task,f.name,'passed',flush=True)
    from .fixtures import group_witness
    f=group_witness();directory=args.output/'expected_run_error'
    job=fixture_job(f,verified_expectations(f),'c1c2_prototype.milestone5_cases:FailingTriton',directory,'cuda',False)
    guarded_command([sys.executable,'-m','c1c2_prototype.worker',str(directory/'job.json')],directory,
                    min(120,deadline-time.monotonic()),env,args.device_uuid)
    r=json.loads((directory/'result.json').read_text())
    assert r['execution']['failure_category']=='run_error' and r['diagnostics']['release_completed']
    assert r['correctness']['status']=='not_measured'
    directory=args.output/'integer_diagnostics'
    guarded_command([sys.executable,'-m','c1c2_prototype.milestone5_diagnostics','--execute-gpu',
                     '--device-uuid',args.device_uuid,'--output',str(directory)],directory,
                    min(120,deadline-time.monotonic()),env,args.device_uuid)
    assert json.loads((directory/'diagnostics.json').read_text())['status']=='passed'
    write_json(args.output/'correctness_summary.json',{'status':'passed','cases':records,'expected_run_errors':1,
                'integer_and_alignment_diagnostics':'passed','measurement_requested':False})
