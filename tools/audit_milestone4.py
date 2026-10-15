"""CPU-only audit of retained M4 outputs and samples; never executes candidates."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from c1c2_prototype.results import compare_output, ulp_distance, write_json
from c1c2_prototype.study_summary import diagnostic_record_valid, valid_record, describe
from c1c2_prototype.environment import same_gpu_uuid
from c1c2_prototype.fixtures import load_fixture
from c1c2_prototype.study_fixtures import sampled_verification
from c1c2_prototype.spec import POLICY, digest_json


def audit(comparison, fixtures, output):
    index=json.loads((fixtures/'index.json').read_text())
    items={c['name']:c for c in index['cases']}
    for item in items.values():
        path=fixtures/item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        f,expected=load_fixture(path,{'calls':1,'name':item['name'],'task':item['task'],'seed':item['seed'],'pair_id':item['pair_id']})
        assert sampled_verification(f,expected[0])==item['assurance']
    results=[];hist={};samples=0;checks=0;references=0;observed=None;source=None;variability=[]
    for path in sorted(comparison.glob('jobs/*/result.json')):
        r=json.loads(path.read_text());assert diagnostic_record_valid(r),path.parent.name
        directory=path.parent;job=json.loads((directory/'job.json').read_text())
        item=items[job['name']]
        assert job['fixture_sha256']==item['sha256'] and job['assurance']==item['assurance']
        assert r['correctness']['policy_sha256']==digest_json(POLICY)
        current=r['environment']['observed_gpu']['uuid']
        if observed is None:observed=current
        assert same_gpu_uuid(current,observed)
        package=r['runner']['source_sha256']
        if source is None:source=package
        assert package==source
        for a in r['artifacts']:
            local=directory/Path(a['path']).name
            assert hashlib.sha256(local.read_bytes()).hexdigest()==a['sha256']
            references+=1
        _,targets=load_fixture(fixtures/item['path'],job)
        with np.load(directory/'actual_outputs.npz') as actual:
            for key in actual.files:
                assert compare_output(actual[key],targets[0])['passed']
                values,counts=np.unique(ulp_distance(actual[key],targets[0]),return_counts=True)
                for k,c in zip(values,counts):hist[str(int(k))]=hist.get(str(int(k)),0)+int(c)
                checks+=1
        n,k=job['axes']['N'],job['axes']['K'];online=job['candidate']=='int8_online'
        assert r['metrics']['canonical_weight_bytes']['value']==n*k//2+2*n*(k//128)+4*n
        assert r['metrics']['persistent_extra_device_bytes']['value']==8*n+(0 if online else k*((n+7)//8)*8)
        assert r['metrics']['persistent_extra_device_bytes']['evidence']['canonical_alias_bytes_excluded']==(n*k//2+2*n*(k//128) if online else 0)
        assert r['energy']['status']=='not_measured'
        samples+=len(r['samples'])
        if r['samples']:
            variability.append({'case':job['name'],'candidate':job['candidate'],'block':job['block'],
                **{field:dict(zip(['min','p05','p50','p95','max'],np.percentile([s[field] for s in r['samples']],[0,5,50,95,100]).tolist())) for field in ['gpu_ms','wall_ms']}})
        results.append(r)
    summary=json.loads((comparison/'summary.json').read_text())
    assert results,'No completed records to audit'
    planned=json.loads((comparison/'schedule.json').read_text())
    complete=(bool(summary['comparisons']) and len(results)==len(planned)
        and all(valid_record(r,p.parent) for r,p in zip(results,sorted(comparison.glob('jobs/*/result.json'))))
        and summary['execution_complete'] and all(c['complete'] for c in summary['comparisons']))
    assert not summary['invalid_records']
    phase_timings={}
    for name in sorted({r['workload']['id'] for r in results}):
        phase_timings[name]={}
        for strategy in ['int8_online','int8_expanded']:
            group=[r for r in results if r['workload']['id']==name and r['candidate']['id']==strategy and r['study']['pass']=='latency']
            if group:
                phase_timings[name][strategy]={phase:{field:describe([r['timings'][phase][field] for r in group])
                    for field in ['wall_ms','gpu_ms']} for phase in ['prepare','first_run']}
    value={'status':'passed' if complete else 'retained_record_checks_passed_execution_incomplete',
           'execution_complete':complete,'planned_records':len(planned),
           'resource_boundaries_verified':all(valid_record(r,p.parent) for r,p in zip(results,sorted(comparison.glob('jobs/*/result.json')))),
           'scope':'retained-record numerical/instrumentation audit; no assertion of exclusive GPU resources or formal benchmark score',
           'records':len(results),'latency_samples':samples,'full_output_checks':checks,'ulp_histogram':hist,
           'worker_artifact_references_verified':references,'same_actual_gpu':True,'GPU_measurement_package_sha256':source,
           'assurance':'all output elements versus exact reference; independent scalar oracle on saved sampled rows/channels only',
           'independent_scalar_target_elements':sum(c['assurance']['independent_output_elements'] for c in items.values()),
           'variability_per_worker':variability,'phase_timings':phase_timings}
    write_json(output,value)
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison',type=Path,required=True);p.add_argument('--fixtures',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.comparison,a.fixtures,a.output)
    print(json.dumps({k:v for k,v in r.items() if k not in ['variability_per_worker','phase_timings']},indent=2))
