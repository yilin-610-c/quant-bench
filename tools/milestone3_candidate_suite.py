"""Controlled M3 correctness sequence; invoked under the foreground budget supervisor."""
import argparse
import json
import os
from pathlib import Path
import traceback


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--device-uuid')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if not args.execute_gpu:
        print('Prepared only; no GPU operation.');return
    if not args.device_uuid or not args.output:
        p.error('Explicit GPU UUID and output required; use milestone3_validate.py for budget enforcement')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=args.device_uuid:
        raise RuntimeError('Supervisor device boundary missing')
    import numpy as np
    from c1c2_prototype.milestone3_cases import positive_cases,lifecycle_cases
    from c1c2_prototype.fixtures import group_witness
    from c1c2_prototype.runner import verified_expectations,fixture_job,subprocess_job
    from c1c2_prototype.results import write_json,ulp_distance
    from c1c2_prototype.summary import output_valid,gpu_validation
    from c1c2_prototype.environment import same_gpu_uuid

    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    records=[];summary={'status':'running','measure_requested':False,'strategies':{},'records':0,
                         'expected_run_errors':0,'failure':None}
    try:
        for candidate,error_class in [('int8_online','FailingOnline'),('int8_expanded','FailingExpanded')]:
            positives=[];hist={};max_abs=0.;previous_weight=None;previous_context=None
            stats={'positive_records':0,'positive_calls':0,'ulp_histogram':hist,
                   'max_absolute_error':0.,'native_gemm_calls':0,'reconstruction_calls':0}
            summary['strategies'][candidate]=stats
            cases=[(f,False) for f in positive_cases()+lifecycle_cases()]
            failure=group_witness();failure.name='controlled-run-exception'
            cases.append((failure,True))
            for index,(fixture,expected_error) in enumerate(cases):
                directory=output/candidate/f'{index:03d}-{fixture.name}'
                # An independent oracle disagreement aborts before candidate execution.
                try:target=verified_expectations(fixture)
                except Exception as exc:
                    write_json(output/'oracle_error.json',{'fixture':fixture.name,'reason':str(exc),'traceback':traceback.format_exc()})
                    raise
                entry=('c1c2_prototype.milestone3_cases:'+error_class) if expected_error else candidate
                job=fixture_job(fixture,target,entry,directory,'cuda',False)
                record=subprocess_job(job,timeout=120)
                records.append(record)
                with (output/'results.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
                summary['records']=len(records)
                print(candidate,fixture.name,record['execution']['status'],record['correctness']['status'],flush=True)
                observed=record['environment']['observed_gpu']
                assert observed and same_gpu_uuid(observed['uuid'],args.device_uuid) and 'H100' in observed['name'], 'Wrong actual device'
                assert record['diagnostics'].get('release_completed') is True, 'release did not complete'
                telemetry=record['diagnostics']['candidate_telemetry'];trace=telemetry['last_gemm']
                assert trace['operator']=='aten::_int_mm' and not trace['fallback']
                assert trace['A_dtype']==trace['B_dtype']=='torch.int8' and trace['D_dtype']=='torch.int32'
                assert trace['device'].startswith('cuda')
                calls=1 if expected_error else len(fixture.calls)
                assert telemetry['gemm_calls']==calls
                assert telemetry['reconstruction_calls']==(calls if candidate=='int8_online' else 1)
                stats['native_gemm_calls']+=telemetry['gemm_calls']
                stats['reconstruction_calls']+=telemetry['reconstruction_calls']
                if expected_error:
                    assert record['execution']['status']=='failed' and record['execution']['failure_category']=='run_error'
                    assert 'controlled exception after INT8 GEMM' in record['execution']['reason']
                    assert record['correctness']['status']=='not_measured'
                    summary['expected_run_errors']+=1
                else:
                    assert output_valid(record), 'Unexplained candidate failure; stop expansion'
                    cases_observed=record['correctness']['cases']
                    assert all(not c['input_mutations'] for c in cases_observed)
                    assert all(c['input_buffer_identities']==cases_observed[0]['input_buffer_identities'] for c in cases_observed)
                    actual=np.load(directory/'actual_outputs.npz')
                    for i,t in enumerate(target):
                        values=actual[f'call_{i}'];distance=ulp_distance(values,t)
                        u,counts=np.unique(distance,return_counts=True)
                        for key,count in zip(u,counts):hist[str(int(key))]=hist.get(str(int(key)),0)+int(count)
                        max_abs=max(max_abs,float(np.abs(values.astype(np.float64)-t.astype(np.float64)).max()))
                    stats.update(positive_records=stats['positive_records']+1,
                                 positive_calls=stats['positive_calls']+calls,max_absolute_error=max_abs)
                    positives.append(record)
                if fixture.name=='m3-C1-same-buffer':
                    previous_weight=record['lifecycle']['weight_key'];previous_context=record['lifecycle']['correctness_context_id']
                if fixture.name=='m3-changed-W-fresh-prepare':
                    assert previous_weight!=record['lifecycle']['weight_key']
                    assert previous_context!=record['lifecycle']['correctness_context_id']
                write_json(output/'summary.json',summary)
            stats.update(gpu_validation(positives,device='cuda',complete=True))
        summary['status']='passed'
    except BaseException as exc:
        summary.update(status='failed',failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(output/'summary.json',summary)


if __name__=='__main__':main()
