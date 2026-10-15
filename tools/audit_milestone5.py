"""CPU-only recheck of retained M5 outputs, PTX, resource evidence and samples."""
import argparse
import json
from pathlib import Path
import numpy as np
from c1c2_prototype.fixtures import load_fixture
from c1c2_prototype.results import compare_output,ulp_distance,write_json
from c1c2_prototype.spec import digest_bytes,digest_json,POLICY
from c1c2_prototype.study_fixtures import chunked_target,sampled_verification
from c1c2_prototype.study_summary import summarize,valid_record


def audit(comparison,fixtures,output):
    if output.exists():raise FileExistsError('Audit output must be new; retained records are immutable')
    index=json.loads((fixtures/'index.json').read_text());items={i['name']:i for i in index['cases']};targets={}
    for name,item in items.items():
        path=fixtures/item['path'];assert digest_bytes(path.read_bytes())==item['sha256']
        f,expected=load_fixture(path,item)
        np.testing.assert_array_equal(chunked_target(f,index['profile']['reference_channel_chunk']),expected[0])
        assert sampled_verification(f,expected[0])==item['assurance']
        targets[name]=expected[0]
    output.mkdir(parents=True)
    summary=summarize(comparison,output/'derived_summary');rows=[];hist={};refs=checks=samples=0
    for path in sorted(comparison.glob('jobs/*/result.json')):
        r=json.loads(path.read_text());directory=path.parent;job=json.loads((directory/'job.json').read_text())
        assert valid_record(r,directory),'Ineligible retained record: '+directory.name
        assert r['protocol']['policy_sha256']==digest_json(POLICY)
        assert job['fixture_sha256']==items[job['name']]['sha256']
        for a in r['artifacts']:
            assert digest_bytes((directory/Path(a['path']).name).read_bytes())==a['sha256'];refs+=1
        target=targets[job['name']]
        with np.load(directory/'actual_outputs.npz',allow_pickle=False) as actual:
            for key in actual.files:
                assert compare_output(actual[key],target)['passed']
                values,counts=np.unique(ulp_distance(actual[key],target),return_counts=True)
                for v,c in zip(values,counts):hist[str(int(v))]=hist.get(str(int(v)),0)+int(c)
                checks+=1
        n,k=job['axes']['N'],job['axes']['K'];candidate=job['candidate']
        canonical=n*k//2+2*n*(k//128)+4*n
        owned={'int8_online':8*n,'int8_expanded':8*n+k*((n+7)//8)*8,'triton_w4':0}[candidate]
        assert r['metrics']['canonical_weight_bytes']['value']==canonical
        assert r['metrics']['persistent_extra_device_bytes']['value']==owned
        assert r['energy']['status']=='not_measured' and r['energy'].get('value') is None
        samples+=len(r['samples'])
        rows.append({'workload':job['name'],'candidate':candidate,'block':job['block'],'pass':job['study_pass'],
            'source_sha256':r['runner']['source_sha256'],'profile_sha256':r['protocol']['profile_sha256']})
    value={'status':'complete' if summary['execution_complete'] else 'valid_retained_records_but_incomplete',
        'records':len(rows),'latency_samples':samples,'full_Y_checks':checks,'ulp_histogram':hist,
        'worker_artifact_hashes_verified':refs,'records_identity':rows,
        'target_assurance':'full chunked exact reference plus sampled independent scalar oracle, complete K',
        'independent_scalar_target_elements':sum(i['assurance']['independent_output_elements'] for i in items.values()),
        'memory_coverage':'owned context tensors and PyTorch allocator observations only; not complete device footprint',
        'agent_execution_readiness':False}
    write_json(output/'audit.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ['comparison','fixtures','output']:p.add_argument('--'+flag,type=Path,required=True)
    a=p.parse_args();print(json.dumps(audit(a.comparison,a.fixtures,a.output),indent=2))
