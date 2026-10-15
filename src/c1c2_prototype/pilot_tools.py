"""Public package export and conservative compatibility helpers; no model launcher."""
import argparse
import json
import math
from pathlib import Path
import shutil
from .spec import ROOT,CONTRACT,POLICY,digest_bytes,digest_json
from .results import write_json

PUBLIC_FILES=['README.md','task.md','api.py','submission.py','visible_tests.py','protocol.json','isolation.md','evaluation_api.py']


def export_package(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    for name in PUBLIC_FILES:
        source=ROOT/'pilot'/name
        if source.is_symlink():raise ValueError('Public export cannot follow symlinks')
        shutil.copyfile(source,output/name)
    (output/'contracts').mkdir()
    shutil.copyfile(CONTRACT,output/'contracts'/CONTRACT.name)
    write_json(output/'policy.json',POLICY)
    stub=output/'docs/research/qserve_feature_to_contract_audit.md';stub.parent.mkdir(parents=True)
    stub.write_text('# Feature provenance only\n\nThe paper is https://arxiv.org/abs/2405.04532v3 . '
                    'This export intentionally omits research implementation/audit artifacts. '
                    'The attached exact contract defines the exploratory task.\n')
    files={str(p.relative_to(output)):digest_bytes(p.read_bytes()) for p in output.rglob('*') if p.is_file()}
    manifest={'id':'c1c2-agent-export-v1','contract_sha256':digest_bytes(CONTRACT.read_bytes()),
              'policy_sha256':digest_json(POLICY),'files':files,
              'readiness':'CPU boundary is separately tested; H100 and real model integration NOT VALIDATED','agent_trajectories_executed':False}
    write_json(output/'manifest.json',manifest)
    return manifest


def launch_readiness(receipt,model_id=None,model_version=None):
    from .agent_protocol import readiness
    result=readiness(receipt,'local-bubblewrap-cpu')
    result['model_identity_supplied']=bool(model_id and model_version)
    return result


def _numeric(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=0


def sanitize_feedback(record,admission=None):
    """Construct an allowlisted projection; never forward candidate/evaluator text."""
    status=record.get('correctness',{}).get('status','not_measured')
    status=status if status in ('pass','fail','not_measured') else 'not_measured'
    category=record.get('execution',{}).get('failure_category')
    allowed={None,'incorrect_numerical','incorrect_shape','incorrect_dtype','input_mutation',
             'unsupported_backend','timeout','oom','invalid_input','run_error','environment_error','invalid_candidate'}
    category=category if category in allowed else 'candidate_error'
    source=record.get('candidate',{}).get('source_sha256')
    # Legacy records lack evaluation/attempt identity. Never release performance on
    # a caller-supplied source-only receipt. V2 uses agent_protocol.feedback.
    admission_status='unknown'
    if admission_status not in ('passed_review','failed_review'):admission_status='unknown'
    reviewed=admission_status=='passed_review'
    gate=status=='pass' and record.get('execution',{}).get('status')=='completed' and record.get('diagnostics',{}).get('release_completed') is True and reviewed
    out={'feedback_version':'pilot-v1','correctness':status,'failure_category':category,
         'compressed_admission':admission_status,
         'performance_scope':'diagnostic_only; not six-block controlled comparison',
         'max_ulps':None,'max_absolute_error':None,'metrics':{}}
    checks=record.get('correctness',{}).get('cases',[])
    for key,field in [('max_ulps','max_ulps'),('max_absolute_error','max_absolute_error')]:
        values=[c[field] for c in checks if _numeric(c.get(field))]
        if values:out[key]=max(values)
    for key,unit in [('prepare_wall','ms'),('first_run','ms'),('run_wall','ms'),('run_gpu_flow','ms'),('persistent_extra_device_bytes','bytes'),('peak_transient_workspace_bytes','bytes')]:
        value=record.get('metrics',{}).get(key,{})
        measured=gate and value.get('status') in ('measured','derived') and _numeric(value.get('value')) and value.get('unit')==unit
        out['metrics'][key]={'status':value['status'] if measured else 'not_measured',
                             'value':value['value'] if measured else None,'unit':unit}
    return out


def budget_check(attempts,search_wall_seconds,final=False):
    """Future operator helper: failures count and unknown/in-flight costs block."""
    config=json.loads((ROOT/'pilot/protocol.json').read_text())['per_trajectory']
    if not _numeric(search_wall_seconds):return {'allowed':False,'reason':'unknown search wall'}
    if len(attempts)>=(config['max_submissions'] if final else config['max_exploration_evaluations']) or search_wall_seconds>=config['search_wall_seconds']-(0 if final else config['final_search_reserve_seconds']):
        return {'allowed':False,'reason':'attempt or search wall budget exhausted'}
    if any(a.get('status')=='running' or not _numeric(a.get('gpu_worker_wall_seconds')) for a in attempts):
        return {'allowed':False,'reason':'unsettled or unknown GPU worker usage'}
    used=sum(a['gpu_worker_wall_seconds'] for a in attempts)
    available=config['gpu_worker_wall_seconds']-used-(0 if final else config['final_gpu_reserve_seconds'])
    return {'allowed':available>0,'max_worker_seconds':max(0,min(config['per_worker_timeout_seconds'],available)),
            'remaining_gpu_worker_seconds':max(0,config['gpu_worker_wall_seconds']-used)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps(export_package(a.output),indent=2))

if __name__=='__main__':main()
