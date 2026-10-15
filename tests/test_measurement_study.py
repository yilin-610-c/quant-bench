import copy
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from c1c2_prototype import measurement,oracle
from c1c2_prototype.study_fixtures import chunked_target,sampled_verification,prepare_dataset,profile
from c1c2_prototype.fixtures import random_pair,group_witness
from c1c2_prototype.runner import fixture_job,verified_expectations
from c1c2_prototype.study_worker import execute_study_job
from c1c2_prototype.int8_candidate import OnlineInt8,ExpandedInt8
from c1c2_prototype.study_summary import valid_record,summarize
from c1c2_prototype.measurement_study import schedule


def test_events_are_primed_reused_and_enclose_action_and_sync(monkeypatch):
    log=[];created=[]
    class Event:
        def __init__(self,**kw):self.name=str(len(created));created.append(self)
        def record(self):log.append('event'+self.name)
        def elapsed_time(self,other):return 2.0
    monkeypatch.setattr(torch.cuda,'Event',Event)
    monkeypatch.setattr(measurement,'synchronize',lambda c:log.append('sync'))
    c=SimpleNamespace(backend='torch',device='cuda',event_stream_joined=True)
    timer=measurement.FlowTimer(c,trusted_stream_boundary=True)
    assert log==['event0','event1','sync']
    log.clear();times=iter([1_000_000,5_000_000])
    def clock():log.append('clock');return next(times)
    monkeypatch.setattr(measurement.time,'perf_counter_ns',clock)
    value,sample=timer.call(lambda:log.append('whole-flow') or 7)
    assert len(created)==2 and value==7 and sample['wall_ms']==4 and sample['gpu_ms']==2
    assert log==['sync','clock','event0','whole-flow','event1','sync','clock']
    c.event_stream_joined=False
    unjoined=measurement.FlowTimer(c)
    times=iter([1_000_000,5_000_000])
    _,sample=unjoined.call(lambda:None)
    assert len(created)==2 and sample['gpu_ms'] is None and sample['gpu_status']=='not_measured'


@pytest.mark.parametrize('backend',['native','cudaMallocAsync'])
def test_allocator_scope_separates_baselines_and_persistent_storage(backend):
    b={'allocated':100,'reserved':256};a=dict(b)
    r=measurement.allocation_observation(b,a,180,512,backend)
    if backend=='native':assert r['peak_increment_bytes']==80 and r['transient_peak']['value']==80
    else:assert r['status']=='invalid' and r['transient_peak']['value'] is None
    changed=measurement.allocation_observation(b,{'allocated':120,'reserved':256},180,512)
    assert changed['status']=='measured' and changed['transient_peak']['value'] is None
    invalid=measurement.allocation_observation(b,a,90,512)
    assert invalid['status']=='invalid' and invalid['peak_increment_bytes'] is None


def test_owned_storage_excludes_borrowed_aliases_without_dropping_owned_views():
    canonical=np.ones(32,np.float32);owned=np.ones(64,np.float32)
    metric=measurement.inventory_metric({'borrow':canonical,'borrow_view':canonical[:3],
        'owned':owned,'owned_view':owned[:3]},'cpu',canonical={'canonical':canonical})
    assert metric['value']==256 and metric['evidence']['canonical_alias_bytes_excluded']==128


@pytest.mark.parametrize('task_index',[0,1])
def test_chunked_full_target_and_sampled_oracle_match_small_full_oracle(task_index):
    f=random_pair((3,5,256),0)[task_index]
    target=chunked_target(f,2)
    np.testing.assert_array_equal(target,oracle.evaluate(f.task,f.weight,f.calls[0]))
    assurance=sampled_verification(f,target,2,3)
    assert assurance['rows']==[0,2] and assurance['channels']==[0,2,4]
    assert assurance['full_K']==256 and not assurance['full_output_independent_oracle']
    corrupted=target.copy();corrupted[0,0]+=1000
    with pytest.raises(AssertionError):sampled_verification(f,corrupted,2,3)


def test_prepared_dataset_has_explicit_assurance_and_stable_inputs(tmp_path):
    config=profile();config['shapes']=[[2,3,128]];config['reference_channel_chunk']=2
    result=prepare_dataset(tmp_path/'dataset',config)
    assert len(result['cases'])==2 and result['cases'][0]['weight_sha256']==result['cases'][1]['weight_sha256']
    assert all(not c['assurance']['full_output_independent_oracle'] for c in result['cases'])
    assert (tmp_path/'dataset/index.json').is_file()


def cpu_job(tmp_path,strategy='int8_online',mode='latency'):
    f=group_witness();target=verified_expectations(f)
    job=fixture_job(f,target,strategy,tmp_path,measure=True)
    config=profile();config.update(warmup=1,rounds=2,iterations=2)
    job.update(study_profile=config,study_pass=mode,block=0,order=['int8_online','int8_expanded'],pair_key='test',
               oracle_verified=False,assurance=sampled_verification(f,target[0]))
    return job


@pytest.mark.parametrize('strategy',['int8_online','int8_expanded'])
@pytest.mark.parametrize('mode',['latency','memory'])
def test_separate_pass_lifecycle_and_missing_gpu_metrics(tmp_path,strategy,mode):
    r=execute_study_job(cpu_job(tmp_path,strategy,mode))
    assert r['execution']['status']=='completed' and r['correctness']['status']=='pass'
    assert r['diagnostics']['release_completed']
    t=r['diagnostics']['candidate_telemetry']
    calls=6 if mode=='latency' else 3
    assert t['gemm_calls']==calls and t['reconstruction_calls']==(calls if strategy=='int8_online' else 1)
    if mode=='latency':
        assert set(r['timings'])=={'prepare','first_run'} and len(r['samples'])==4
        assert not r['memory_observations'] and r['metrics']['run_gpu_flow']['value'] is None
    else:
        assert not r['timings'] and not r['samples']
        assert all(m['status']=='not_measured' for m in r['memory_observations'].values())
    assert not valid_record(r),'CPU evidence cannot become valid H100 measurement'


@pytest.mark.parametrize('fault',['numerical','release'])
def test_bad_output_or_release_cannot_be_valid_comparison(tmp_path,monkeypatch,fault):
    from c1c2_prototype import study_worker
    class Bad(OnlineInt8):
        def run(self,*a):
            super().run(*a)
            if fault=='numerical':a[-1].add_(1000)
        def release(self,ctx):
            super().release(ctx)
            if fault=='release':raise RuntimeError('controlled release failure')
    monkeypatch.setattr(study_worker,'load_candidate',lambda name,device:Bad(device))
    r=execute_study_job(cpu_job(tmp_path))
    assert r['execution']['status']=='failed' and not valid_record(r)
    assert r['execution']['failure_category']==('incorrect_numerical' if fault=='numerical' else 'run_error')


def synthetic_gpu_record(tmp_path,strategy,block,delay):
    r=execute_study_job(cpu_job(tmp_path,strategy))
    r['environment']['observed_gpu']={'name':'NVIDIA H100','uuid':'00000000-0000-0000-0000-000000000001'}
    r['workload']['sha256']='same-fixture';r['study']['block']=block
    r['samples']=[dict(s,gpu_ms=delay,wall_ms=delay+1,gpu_status='measured') for s in r['samples']]
    r['timings']={k:dict(v,gpu_ms=delay,wall_ms=delay+1,gpu_status='measured') for k,v in r['timings'].items()}
    attach_resource_evidence(r,tmp_path)
    return r


def test_summary_requires_complete_pairs_and_preserves_missing_as_null(tmp_path):
    for block in range(2):
        for strategy,delay in [('int8_online',4),('int8_expanded',2)]:
            directory=tmp_path/'jobs'/f'{block}-{strategy}';directory.mkdir(parents=True)
            r=synthetic_gpu_record(directory,strategy,block,delay)
            (directory/'result.json').write_text(json.dumps(r))
    write_synthetic_run_identity(tmp_path,r)
    result=summarize(tmp_path);entry=result['comparisons'][0]
    assert entry['complete_paired_blocks']==2 and not entry['complete']
    assert entry['latency']['gpu_ms']['online_minus_expanded_ms']['value'] is None
    assert not entry['memory_complete'] and entry['comparison_status']=='insufficient_evidence'
    for p in (tmp_path/'jobs').glob('*/result.json'):
        r=json.loads(p.read_text())
        if r['candidate']['id']=='int8_expanded':r['diagnostics']['release_completed']=False
        p.write_text(json.dumps(r))
    entry=summarize(tmp_path)['comparisons'][0]
    assert entry['complete_paired_blocks']==0
    assert entry['latency']['gpu_ms']['online']['value'] is None


def test_schedule_is_counterbalanced_and_deterministic():
    a=schedule(profile());assert a==schedule(profile()) and len(a)==6
    assert sum(x[0]=='int8_online' for x in a)==3


def test_study_default_gpu_phase_does_not_execute_or_create_output(tmp_path,monkeypatch,capsys):
    from c1c2_prototype import measurement_study as cli
    monkeypatch.setattr('sys.argv',['study','--phase','validate-instruments','--output',str(tmp_path/'not-created')])
    cli.main()
    assert 'Prepared only' in capsys.readouterr().out and not (tmp_path/'not-created').exists()


def test_timeout_records_missing_result_stage_and_owned_process_identity(tmp_path):
    import os,sys,subprocess
    from c1c2_prototype.measurement_study import bounded_command
    from c1c2_prototype.results import new_record
    job=cpu_job(tmp_path)
    (tmp_path/'job.json').write_text(json.dumps(job))
    checkpoint=new_record(job);checkpoint['study']={'pass':'latency'}
    checkpoint['execution']['last_stage']='environment_initialization'
    (tmp_path/'stage.json').write_text(json.dumps(checkpoint))
    with pytest.raises(subprocess.TimeoutExpired):
        bounded_command([sys.executable,'-c','import time; time.sleep(5)'],tmp_path,.1,
                        dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    r=json.loads((tmp_path/'result.json').read_text())
    assert r['execution']['failure_category']=='timeout'
    assert r['execution']['last_stage']=='environment_initialization'
    assert r['correctness']['status']=='not_measured' and r['diagnostics']['release_completed'] is False
    assert json.loads((tmp_path/'process.json').read_text())['pid_in_supervisor_namespace']>0
    assert json.loads((tmp_path/'process_exit.json').read_text())['timed_out']


def test_foreground_resource_guard_does_not_treat_unknown_context_as_free(tmp_path,monkeypatch):
    from c1c2_prototype import measurement_study as cli
    bare='00000000-0000-0000-0000-000000000001'
    def query(argv,**kwargs):
        raw='GPU-'+bare+', 42\n' if '--query-compute-apps=gpu_uuid,pid' in argv else 'GPU-'+bare+', H100, 0, 0, driver\n'
        return SimpleNamespace(returncode=0,stdout=raw,stderr='')
    monkeypatch.setattr(cli.subprocess,'run',query)
    assert not cli.process_guard(bare,tmp_path/'present.json')
    monkeypatch.setattr(cli.subprocess,'run',lambda argv,**kw:SimpleNamespace(returncode=0,stdout=(
        '' if '--query-compute-apps=gpu_uuid,pid' in argv else 'GPU-'+bare+', H100, 0, 0, driver\n'),stderr=''))
    assert cli.process_guard(bare,tmp_path/'absent.json')


def test_missing_worker_result_is_reported_as_incomplete_without_rewriting_raw(tmp_path):
    root=tmp_path/'raw';directory=root/'jobs'/'missing';directory.mkdir(parents=True)
    job=cpu_job(directory)
    (directory/'job.json').write_text(json.dumps(job))
    from c1c2_prototype.results import new_record
    r=new_record(job);r['execution']['last_stage']='environment_initialization'
    (directory/'stage.json').write_text(json.dumps(r))
    (root/'schedule.json').write_text(json.dumps([{'name':'missing'}]))
    result=summarize(root,tmp_path/'analysis')
    assert result['record_count']==0 and not result['execution_complete']
    assert result['missing_worker_results'][0]['last_stage']=='environment_initialization'
    assert not (root/'summary.json').exists()


def test_unfinished_budget_attempt_blocks_new_gpu_work_before_any_query(tmp_path,monkeypatch):
    from c1c2_prototype import measurement_study as cli
    bare='00000000-0000-0000-0000-000000000001'
    ledger=tmp_path/'ledger.json'
    ledger.write_text(json.dumps({'gpu_uuid':bare,'max_seconds':1800,'used_seconds':0,
                                 'attempts':[{'phase':'validate-instruments','status':'running'}]}))
    monkeypatch.setattr(cli,'idle_guard',lambda *a:pytest.fail('must not query/launch GPU'))
    monkeypatch.setattr('sys.argv',['study','--phase','validate-instruments','--execute-gpu','--device-uuid',bare,
        '--allocation-note','test-only','--ledger',str(ledger),'--output',str(tmp_path/'output')])
    with pytest.raises(RuntimeError,match='Unfinished budget attempt'):cli.main()
    assert not (tmp_path/'output').exists()


def test_offline_summary_never_rewrites_retained_summary(tmp_path,monkeypatch):
    from c1c2_prototype import measurement_study as cli
    raw=tmp_path/'raw';raw.mkdir();(raw/'summary.json').write_text('immutable original')
    monkeypatch.setattr('sys.argv',['study','--phase','summarize','--comparison',str(raw),'--output',str(tmp_path/'derived')])
    cli.main()
    assert (raw/'summary.json').read_text()=='immutable original'
    assert not json.loads((tmp_path/'derived/summary.json').read_text())['execution_complete']



def attach_resource_evidence(r,directory):
    from c1c2_prototype.resource_evidence import evidence_entry
    bare=r['environment']['observed_gpu']['uuid']
    def boundary(t):
        return {'schema':'worker-boundary-v2','device_uuid':bare,'status':'clear',
                'started_utc':f'2026-10-15T00:00:0{t}+00:00','finished_utc':f'2026-10-15T00:00:0{t}+00:00',
                'queries':{'gpu':{'returncode':0,'stdout':f'{bare}, H100, 0, 0, driver\n'},
                           'processes':{'returncode':0,'stdout':''}}}
    evidence={'before':boundary(0),'after':boundary(3),'worker_exit':{
        'returncode':0,'timed_out':False,'pid_in_supervisor_namespace':42,
        'started_utc':'2026-10-15T00:00:01+00:00','finished_utc':'2026-10-15T00:00:02+00:00'}}
    r['study'].update(run_id='synthetic-study',resource_status='clear_at_worker_boundaries',resource_evidence={})
    for key,value in evidence.items():
        path=directory/(key+'.json');path.write_text(json.dumps(value))
        r['study']['resource_evidence'][key]=evidence_entry(path)


@pytest.mark.parametrize('fault',['missing','status_only','query_error','unknown_gpu','context',
                                  'late_before','exit_failure','timeout','raw_tampering'])
def test_missing_or_bad_resource_proof_is_never_clean(tmp_path,fault):
    from c1c2_prototype.study_summary import diagnostic_record_valid
    r=synthetic_gpu_record(tmp_path,'int8_online',0,4)
    assert valid_record(r,tmp_path) and diagnostic_record_valid(r)
    e=r['study']['resource_evidence']
    if fault=='missing':r['study'].pop('resource_status')
    elif fault=='status_only':r['study'].pop('resource_evidence')
    elif fault=='query_error':e['before']['value']['queries']['gpu']['returncode']=1
    elif fault=='unknown_gpu':e['after']['value']['queries']['gpu']['stdout']='[N/A]'
    elif fault=='context':e['after']['value']['queries']['processes']['stdout']=r['environment']['observed_gpu']['uuid']+', 99'
    elif fault=='late_before':e['before']['value']['finished_utc']='2026-10-15T00:01:00+00:00'
    elif fault=='exit_failure':e['worker_exit']['value']['returncode']=1
    elif fault=='timeout':e['worker_exit']['value']['timed_out']=True
    else:(tmp_path/'before.json').write_text('{}')
    assert not valid_record(r,tmp_path) and diagnostic_record_valid(r)


def complete_synthetic_study(root):
    from c1c2_prototype.results import write_json
    base=synthetic_gpu_record(root,'int8_online',0,4)
    planned=[]
    for mode in ['latency','memory']:
        for block in (range(6) if mode=='latency' else [0]):
            for candidate,delay in [('int8_online',4),('int8_expanded',2)]:
                name=f'{candidate}-{block}-{mode}';directory=root/'jobs'/name;directory.mkdir(parents=True)
                r=copy.deepcopy(base);r['record_id']=name;r['candidate']['id']=candidate
                r['study'].update(block=block,**{'pass':mode})
                if mode=='latency':
                    r['samples']=[dict(s,gpu_ms=delay,wall_ms=delay+1) for s in r['samples']]
                else:
                    r['samples']=[];r['timings']={}
                    r['metrics']['persistent_extra_device_bytes']=copy.deepcopy(r['metrics']['host_persistent_bytes'])
                    r['memory_observations']={k:measurement.allocation_observation(
                        {'allocated':100,'reserved':256},{'allocated':100,'reserved':256},180,256)
                        for k in ['prepare','first_run','steady_run']}
                attach_resource_evidence(r,directory);write_json(directory/'result.json',r);planned.append(name)
    write_json(root/'schedule.json',planned)
    write_synthetic_run_identity(root,base)


def write_synthetic_run_identity(root,r):
    (root/'run_identity.json').write_text(json.dumps({'run_id':r['study']['run_id'],
        'source_sha256':r['runner']['source_sha256'],'profile_sha256':r['protocol']['profile_sha256']}))


def test_only_complete_current_run_pairs_with_both_memory_passes_are_compared(tmp_path):
    complete_synthetic_study(tmp_path)
    result=summarize(tmp_path);entry=result['comparisons'][0]
    assert result['execution_complete'] and entry['eligible_for_controlled_comparison']
    assert entry['latency']['gpu_ms']['online_minus_expanded_ms']['median']==2
    assert entry['latency']['gpu_ms']['online_over_expanded_ratio']['median']==2
    path=tmp_path/'jobs/int8_expanded-0-memory/result.json'
    r=json.loads(path.read_text());r['study']['run_id']='historical-run';path.write_text(json.dumps(r))
    result=summarize(tmp_path);entry=result['comparisons'][0]
    assert not result['execution_complete'] and not entry['memory_complete']
    assert entry['latency']['gpu_ms']['online']['value'] is None


@pytest.mark.parametrize('field',['source','profile','environment','run'])
def test_different_measurement_identity_is_not_a_pair(tmp_path,field):
    complete_synthetic_study(tmp_path)
    path=tmp_path/'jobs/int8_expanded-0-latency/result.json';r=json.loads(path.read_text())
    if field=='source':r['runner']['source_sha256']='different'
    elif field=='profile':r['protocol']['profile_sha256']='different'
    elif field=='environment':r['environment']['packages']['torch']='different'
    else:r['study']['run_id']='different'
    path.write_text(json.dumps(r));entry=summarize(tmp_path)['comparisons'][0]
    assert entry['complete_paired_blocks']==5 and not entry['eligible_for_controlled_comparison']
    assert entry['latency']['gpu_ms']['online']['value'] is None


def test_failed_worker_still_checks_post_exit_resource_boundary(tmp_path,monkeypatch):
    import os,sys,subprocess
    from c1c2_prototype import measurement_study as cli
    observed=[]
    def guard(uuid,path):observed.append(path.name);return True
    monkeypatch.setattr(cli,'process_guard',guard)
    with pytest.raises(subprocess.TimeoutExpired):
        cli.guarded_command([sys.executable,'-c','import time; time.sleep(5)'],tmp_path,.1,
                            dict(os.environ,CUDA_VISIBLE_DEVICES=''),'test-uuid')
    assert observed==['gpu_processes_before.json','gpu_processes_after.json']
    exit=json.loads((tmp_path/'process_exit.json').read_text())
    assert exit['timed_out'] and exit['finished_utc']>=exit['started_utc']


def test_unknown_steady_transient_is_diagnostic_not_complete_memory(tmp_path):
    from c1c2_prototype.study_summary import diagnostic_record_valid
    complete_synthetic_study(tmp_path)
    path=tmp_path/'jobs/int8_online-0-memory/result.json';r=json.loads(path.read_text())
    r['memory_observations']['steady_run']['transient_peak'].update(status='not_measured',value=None)
    assert diagnostic_record_valid(r) and not valid_record(r,path.parent)


def test_missing_run_identity_cannot_merge_individually_valid_workers(tmp_path):
    complete_synthetic_study(tmp_path)
    (tmp_path/'run_identity.json').unlink()
    result=summarize(tmp_path)
    assert not result['execution_complete'] and len(result['ineligible_records'])==14
    assert result['valid_diagnostic_records']==14



@pytest.mark.parametrize('utilization',[2,100])
def test_past_utilization_is_retained_and_cannot_alone_identify_current_context(tmp_path,monkeypatch,utilization):
    from c1c2_prototype import measurement_study as cli
    bare='00000000-0000-0000-0000-000000000001'
    def query(argv,**kwargs):
        raw='' if '--query-compute-apps=gpu_uuid,pid' in argv else f'{bare}, H100, 0, {utilization}, driver\n'
        return SimpleNamespace(returncode=0,stdout=raw,stderr='')
    monkeypatch.setattr(cli.subprocess,'run',query)
    assert cli.process_guard(bare,tmp_path/'boundary.json')
    raw=json.loads((tmp_path/'boundary.json').read_text())
    assert raw['schema']=='worker-boundary-v2' and str(utilization) in raw['queries']['gpu']['stdout']
    raw['queries']['processes']['stdout']=bare+', 42'
    from c1c2_prototype.resource_evidence import boundary_clear
    assert not boundary_clear(raw,bare)
