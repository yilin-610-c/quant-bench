"""Paired-block descriptive summaries. No leaderboard or combined score."""
import csv
import json
from pathlib import Path
import numpy as np
from .environment import same_gpu_uuid
from .results import write_json


def valid_record(r):
    c=r['correctness'];config=r['protocol']['measurement_profile']
    observed=r['environment'].get('observed_gpu') or {}
    common=(r['execution']['status']=='completed' and c['status']=='pass'
        and c['cases_completed']==c['cases_planned']==c['cases_passed']
        and r['diagnostics'].get('release_completed') is True
        and 'H100' in observed.get('name','') and same_gpu_uuid(observed.get('uuid'),observed.get('uuid'))
        and r['study'].get('resource_status') not in ('nonidle_after_worker','contended'))
    if not common:return False
    if r['study']['pass']=='latency':
        expected=config['iterations']*config['rounds']
        return len(r['samples'])==expected and all(
            s['gpu_status']=='measured' and s['gpu_ms'] is not None
            and np.isfinite(s['gpu_ms']) and s['gpu_ms']>0
            and np.isfinite(s['wall_ms']) and s['wall_ms']>0 for s in r['samples'])
    return set(r['memory_observations'])=={'prepare','first_run','steady_run'} and all(
        p['status']=='measured' for p in r['memory_observations'].values())


def describe(values, resamples=2000, seed=0):
    a=np.asarray(values,np.float64)
    if a.size==0:return {'status':'not_measured','value':None,'reason':'no complete paired blocks'}
    rng=np.random.default_rng(seed)
    boot=np.median(a[rng.integers(0,len(a),(resamples,len(a)))] ,axis=1)
    return {'status':'derived','median':float(np.median(a)),
            'iqr':np.percentile(a,[25,75]).tolist(),'descriptive_95pct_bootstrap':np.percentile(boot,[2.5,97.5]).tolist(),
            'blocks':len(a),'unit_of_resampling':'paired block; not individual calls','seed':seed}


def summarize(root, output=None):
    root=Path(root)
    output=root if output is None else Path(output)
    output.mkdir(parents=True,exist_ok=True)
    paths=sorted(root.glob('jobs/*/result.json'))
    records=[json.loads(p.read_text()) for p in paths]
    groups={}
    for r in records:
        axes=r['workload']['axes'];key=(axes['M'],axes['N'],axes['K'],r['task']['id'])
        groups.setdefault(key,[]).append(r)
    schedule_path=root/'schedule.json'
    planned=json.loads(schedule_path.read_text()) if schedule_path.exists() else None
    missing=[]
    for directory in sorted((root/'jobs').glob('*')):
        if (directory/'job.json').exists() and not (directory/'result.json').exists():
            checkpoint=directory/'stage.json'
            state=json.loads(checkpoint.read_text()) if checkpoint.exists() else None
            missing.append({'job':directory.name,'last_stage':state['execution'].get('last_stage') if state else None,
                            'status':'worker_result_missing; inspect supervisor failure evidence'})
    result={'mode':'exploratory','comparison_scope':'within-study; no formal benchmark score',
            'comparisons':[],'record_count':len(records),'planned_records':len(planned) if planned is not None else None,
            'missing_worker_results':missing,
            'execution_complete':bool(records) and planned is not None and len(records)==len(planned) and not missing and all(valid_record(r) for r in records),
            'invalid_records':[r['record_id'] for r in records if not valid_record(r)],
            'uncertainty':'descriptive paired-block bootstrap in one shared-node session; no cross-day inference',
            'C2_minus_C1_is_quantization_cost':False,'timing_difference_is_isolated_reconstruction_kernel_time':False}
    csv_rows=[]
    for key,group in sorted(groups.items()):
        config=group[0]['protocol']['measurement_profile'];pairs={};memory={}
        for r in group:
            if not valid_record(r):continue
            if r['study']['pass']=='latency':pairs.setdefault(r['study']['block'],{})[r['candidate']['id']]=r
            else:memory[r['candidate']['id']]={
                'canonical_bytes':r['metrics']['canonical_weight_bytes'],
                'owned_prepared_bytes':r['metrics']['persistent_extra_device_bytes'],
                'phases':r['memory_observations']}
        complete=[]
        for block,pair in sorted(pairs.items()):
            if set(pair)!={'int8_online','int8_expanded'}:continue
            a,b=pair['int8_online'],pair['int8_expanded']
            if (a['workload']['sha256']!=b['workload']['sha256']
                or a['protocol']['profile_sha256']!=b['protocol']['profile_sha256']
                or not same_gpu_uuid(a['environment']['observed_gpu']['uuid'],b['environment']['observed_gpu']['uuid'])):
                continue
            complete.append(pair)
        entry={'axes':dict(zip(['M','N','K'],key[:3])),'task':key[3],'complete_paired_blocks':len(complete),
               'planned_paired_blocks':config['paired_blocks'],'complete':len(complete)==config['paired_blocks'],
               'resource_boundary_checks_observed':bool(complete) and all(
                   r['study'].get('resource_status')=='clear_at_worker_boundaries' for p in complete for r in p.values()),
               'memory':memory,'latency':{},'wall_amortization':[]}
        for field in ['gpu_ms','wall_ms']:
            online=[float(np.median([s[field] for s in p['int8_online']['samples']])) for p in complete]
            expanded=[float(np.median([s[field] for s in p['int8_expanded']['samples']])) for p in complete]
            entry['latency'][field]={
                'online':describe(online,config['bootstrap_resamples'],config['seed']),
                'expanded':describe(expanded,config['bootstrap_resamples'],config['seed']),
                'online_minus_expanded_ms':describe(np.array(online)-expanded,config['bootstrap_resamples'],config['seed']),
                'online_over_expanded_ratio':describe(np.array(online)/expanded if expanded else [],config['bootstrap_resamples'],config['seed'])}
            if complete:
                row={'M':key[0],'N':key[1],'K':key[2],'task':key[3],'metric':field,'blocks':len(complete)}
                for label,data in entry['latency'][field].items():row[label]=data['median']
                csv_rows.append(row)
        for reuse in config['reuse_counts']:
            curve={'R':reuse,'scope':'prepare + fresh-context first + (R-1)*steady wall; excludes init/load/staging'}
            for strategy in ['int8_online','int8_expanded']:
                costs=[]
                for pair in complete:
                    r=pair[strategy];t=r['timings'];steady=np.median([s['wall_ms'] for s in r['samples']])
                    costs.append((t['prepare']['wall_ms']+t['first_run']['wall_ms']+(reuse-1)*steady)/reuse)
                curve[strategy]=describe(costs,config['bootstrap_resamples'],config['seed'])
            entry['wall_amortization'].append(curve)
        result['comparisons'].append(entry)
    write_json(output/'summary.json',result)
    if csv_rows:
        with (output/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    return result
