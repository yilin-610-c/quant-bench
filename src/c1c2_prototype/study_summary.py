"""Paired-block descriptive summaries. No leaderboard or combined score."""
import csv
import json
from pathlib import Path
import numpy as np
from .environment import same_gpu_uuid
from .results import write_json
from .resource_evidence import resource_evidence_valid


def _diagnostic_record_valid(r):
    """Numerical/instrumentation validity alone does not establish resource eligibility."""
    c=r['correctness'];config=r['protocol']['measurement_profile']
    observed=r['environment'].get('observed_gpu') or {}
    common=(r['execution']['status']=='completed' and c['status']=='pass'
        and c['cases_completed']==c['cases_planned']==c['cases_passed']
        and r['diagnostics'].get('release_completed') is True
        and 'H100' in observed.get('name','') and same_gpu_uuid(observed.get('uuid'),observed.get('uuid')))
    if not common:return False
    if r['study']['pass']=='latency':
        expected=config['iterations']*config['rounds']
        if set(r['timings'])!={'prepare','first_run'}:return False
        return len(r['samples'])==expected and expected>0 and all(
            s['gpu_status']=='measured' and s['gpu_ms'] is not None
            and np.isfinite(s['gpu_ms']) and s['gpu_ms']>0
            and np.isfinite(s['wall_ms']) and s['wall_ms']>0 for s in r['samples']+list(r['timings'].values()))
    return r['study']['pass']=='memory' and set(r['memory_observations'])=={'prepare','first_run','steady_run'} and all(
        p['status']=='measured' for p in r['memory_observations'].values())


def diagnostic_record_valid(r):
    try:return _diagnostic_record_valid(r)
    except (KeyError,TypeError,ValueError):return False


def valid_record(r, directory=None):
    try:
        if not diagnostic_record_valid(r) or not resource_evidence_valid(r,directory):return False
        config=r['protocol']['measurement_profile']
        if 'triton_w4' in config.get('candidates',[]):
            from .study_telemetry import verify_controlled_telemetry,verify_compiled_evidence
            calls=1+config['warmup']+(config['rounds']*config['iterations'] if r['study']['pass']=='latency' else 1)
            verify_controlled_telemetry(r,r['candidate']['id'],calls)
            if r['candidate']['id']=='triton_w4':
                assert r['diagnostics']['candidate_telemetry']['last_gemm']['prepare_kernel_match']
                verify_compiled_evidence(r,directory)
        if r['study']['pass']=='memory':
            transient=r['memory_observations']['steady_run']['transient_peak']
            if transient['status']!='derived' or transient['value'] is None or transient['value']<0:return False
            if r['metrics']['canonical_weight_bytes']['status']!='measured':return False
            if r['metrics']['persistent_extra_device_bytes']['status']!='derived':return False
        return True
    except (KeyError,TypeError,ValueError,AssertionError,OSError):return False


def measurement_identity(r):
    """Pair and memory-pass compatibility; old runs cannot be silently merged."""
    return {k:v for k,v in {
        'run_id':r['study'].get('run_id'),'source':r['runner']['source_sha256'],
        'contract':r['task']['contract']['sha256'],'policy':r['protocol']['policy_sha256'],
        'profile':r['protocol']['profile_sha256'],'fixture':r['workload']['sha256'],
        'python':r['environment']['python'],'packages':r['environment']['packages'],
        'driver':r['study']['resource_evidence']['before']['value']['queries']['gpu']['stdout'].strip().split(',')[-1].strip(),
        'gpu':{k:v for k,v in r['environment']['observed_gpu'].items() if k!='uuid'}
    }.items()}


def compatible(a,b):
    return (measurement_identity(a)==measurement_identity(b)
            and same_gpu_uuid(a['environment']['observed_gpu']['uuid'],b['environment']['observed_gpu']['uuid']))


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
    identity_path=root/'run_identity.json'
    identity=json.loads(identity_path.read_text()) if identity_path.exists() else {}
    eligible={r['record_id']:bool(valid_record(r,p.parent) and identity
        and r['study'].get('run_id')==identity.get('run_id')
        and r['runner']['source_sha256']==identity.get('source_sha256')
        and r['protocol']['profile_sha256']==identity.get('profile_sha256')) for r,p in zip(records,paths)}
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
    result={'summary_revision':'m4-followup-strict-v1','mode':'exploratory','comparison_scope':'within-study; no formal benchmark score',
            'comparisons':[],'record_count':len(records),'planned_records':len(planned) if planned is not None else None,
            'missing_worker_results':missing,
            'execution_complete':bool(records) and planned is not None and len(records)==len(planned) and not missing and all(eligible.values()),
            'ineligible_records':[r['record_id'] for r in records if not eligible[r['record_id']]],
            'invalid_records':[r['record_id'] for r in records if not diagnostic_record_valid(r)],
            'valid_diagnostic_records':sum(diagnostic_record_valid(r) for r in records),
            'eligibility':'positive raw resource/exit evidence; six pairs and both memory passes; same run/source/profile/device/environment',
            'uncertainty':'descriptive paired-block bootstrap in one shared-node session; no cross-day inference',
            'C2_minus_C1_is_quantization_cost':False,'timing_difference_is_isolated_reconstruction_kernel_time':False}
    csv_rows=[]
    for key,group in sorted(groups.items()):
        config=group[0]['protocol']['measurement_profile'];pairs={};memory={};memory_records={}
        names=config.get('candidates',['int8_online','int8_expanded'])
        for r in group:
            if not eligible[r['record_id']]:continue
            if r['study']['pass']=='latency':pairs.setdefault(r['study']['block'],{})[r['candidate']['id']]=r
            else:
                memory_records[r['candidate']['id']]=r
                memory[r['candidate']['id']]={
                'canonical_bytes':r['metrics']['canonical_weight_bytes'],
                'owned_prepared_bytes':r['metrics']['persistent_extra_device_bytes'],
                'phases':r['memory_observations']}
        complete=[]
        for block,pair in sorted(pairs.items()):
            if set(pair)!=set(names):continue
            if not all(compatible(pair[names[0]],r) for r in pair.values()):continue
            if len(names)==3:
                order=pair[names[0]]['study']['order']
                if sorted(order)!=sorted(names) or any(r['study']['order']!=order for r in pair.values()):continue
            complete.append(pair)
        eligible_pairs=complete
        memory_complete=(set(memory_records)==set(names) and bool(complete)
            and all(compatible(complete[0][names[0]],r) for r in memory_records.values()))
        comparison_complete=(len(complete)==config['paired_blocks'] and memory_complete
            and all(compatible(complete[0][names[0]],r) for pair in complete for r in pair.values()))
        if len(names)==3:
            comparison_complete=(comparison_complete and set(pairs)==set(range(6))
                and len({tuple(p[names[0]]['study']['order']) for p in complete})==6)
        if not comparison_complete:complete=[]
        entry={'axes':dict(zip(['M','N','K'],key[:3])),'task':key[3],'complete_paired_blocks':len(eligible_pairs),'memory_complete':memory_complete,
               'planned_paired_blocks':config['paired_blocks'],'complete':comparison_complete,'eligible_for_controlled_comparison':comparison_complete,
               'comparison_status':'complete' if comparison_complete else 'insufficient_evidence',
               'resource_boundary_checks_observed':bool(eligible_pairs) and all(
                   r['study'].get('resource_status')=='clear_at_worker_boundaries' for p in eligible_pairs for r in p.values()),
               'memory':memory,'latency':{},'wall_amortization':[]}
        entry['phases']={}
        for strategy in names:
            entry['phases'][strategy]={phase:{field:describe(
                [p[strategy]['timings'][phase][field] for p in complete],config['bootstrap_resamples'],config['seed'])
                for field in ['gpu_ms','wall_ms']} for phase in ['prepare','first_run']}
            entry['phases'][strategy]['excluded_wall_ms']={name:describe(
                [p[strategy]['diagnostics'].get(name) for p in complete
                 if p[strategy]['diagnostics'].get(name) is not None],config['bootstrap_resamples'],config['seed'])
                for name in ['excluded_environment_initialization_wall_ms','excluded_staging_and_output_allocation_wall_ms']}
        entry['pairwise']={}
        for field in ['gpu_ms','wall_ms']:
            values={name:[float(np.median([s[field] for s in p[name]['samples']])) for p in complete] for name in names}
            entry['latency'][field]={name:describe(v,config['bootstrap_resamples'],config['seed']) for name,v in values.items()}
            comparisons=config.get('contrasts',[['int8_online','int8_expanded']])
            for left,right in comparisons:
                contrast=left+'_vs_'+right
                a,b=np.asarray(values[left]),np.asarray(values[right])
                stats={'left':describe(a,config['bootstrap_resamples'],config['seed']),
                       'right':describe(b,config['bootstrap_resamples'],config['seed']),
                       'left_minus_right_ms':describe(a-b,config['bootstrap_resamples'],config['seed']),
                       'left_over_right_ratio':describe(a/b if len(b) else [],config['bootstrap_resamples'],config['seed'])}
                entry['pairwise'].setdefault(contrast,{})[field]=stats
                if complete and 'candidates' in config:
                    csv_rows.append({'M':key[0],'N':key[1],'K':key[2],'task':key[3],'metric':field,
                        'blocks':len(complete),'contrast':contrast,**{k:v['median'] for k,v in stats.items()}})
            if 'candidates' not in config:  # retain M4 public field names and CSV shape
                old=entry['pairwise']['int8_online_vs_int8_expanded'][field]
                entry['latency'][field]={'online':old['left'],'expanded':old['right'],
                    'online_minus_expanded_ms':old['left_minus_right_ms'],'online_over_expanded_ratio':old['left_over_right_ratio']}
                if complete:
                    csv_rows.append({'M':key[0],'N':key[1],'K':key[2],'task':key[3],'metric':field,
                        'blocks':len(complete),**{k:v['median'] for k,v in entry['latency'][field].items()}})
        for reuse in config['reuse_counts']:
            curve={'R':reuse,'scope':'prepare + fresh-context first + (R-1)*steady wall; excludes init/load/staging'}
            for strategy in names:
                costs=[]
                for pair in complete:
                    r=pair[strategy];t=r['timings'];steady=np.median([s['wall_ms'] for s in r['samples']])
                    costs.append((t['prepare']['wall_ms']+t['first_run']['wall_ms']+(reuse-1)*steady)/reuse)
                curve[strategy]=describe(costs,config['bootstrap_resamples'],config['seed'])
            entry['wall_amortization'].append(curve)
        result['comparisons'].append(entry)
    result['execution_complete']=result['execution_complete'] and bool(result['comparisons']) and all(c['complete'] for c in result['comparisons'])
    if any('triton_w4' in r['protocol']['measurement_profile'].get('candidates',[]) for r in records):
        result['summary_revision']='m5-three-strategy-v1'
        result['eligibility']='positive raw resource/exit/backend evidence; six complete three-strategy permutations and all three memory passes; same run/source/profile/device/environment'
    write_json(output/'summary.json',result)
    if csv_rows:
        with (output/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    return result
