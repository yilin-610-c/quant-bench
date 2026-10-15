"""Positive worker-boundary evidence, not a reservation or full health certificate."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from .environment import same_gpu_uuid
from .results import write_json
from .spec import digest_bytes


def observe_boundary(device_uuid, output):
    record={'schema':'worker-boundary-v2','device_uuid':device_uuid,
            'utilization_role':'historical sample retained; not instantaneous context occupancy',
            'started_utc':datetime.now(timezone.utc).isoformat(),'queries':{},'status':'unknown'}
    commands={
        'gpu':['nvidia-smi','-i',device_uuid,'--query-gpu=uuid,name,memory.used,utilization.gpu,driver_version',
               '--format=csv,noheader,nounits'],
        'processes':['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits']}
    try:
        for key,argv in commands.items():
            result=subprocess.run(argv,capture_output=True,text=True,timeout=10)
            record['queries'][key]={'argv':argv,'returncode':result.returncode,
                                   'stdout':result.stdout,'stderr':result.stderr}
        record['status']='clear' if boundary_clear(record,device_uuid) else 'not_clear'
    except Exception as exc:
        record['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        record['finished_utc']=datetime.now(timezone.utc).isoformat()
        write_json(output,record)
    return record['status']=='clear'


def boundary_clear(record, device_uuid):
    try:
        if record['schema']!='worker-boundary-v2' or not same_gpu_uuid(record['device_uuid'],device_uuid):return False
        gpu,apps=(record['queries'][k] for k in ['gpu','processes'])
        if gpu['returncode']!=0 or apps['returncode']!=0:return False
        rows=[x for x in gpu['stdout'].splitlines() if x.strip()]
        if len(rows)!=1:return False
        fields=[x.strip() for x in rows[0].split(',')]
        if (len(fields)!=5 or not same_gpu_uuid(fields[0],device_uuid) or 'H100' not in fields[1]
            or not 0<=int(fields[2])<=64 or not 0<=int(fields[3])<=100 or not fields[4]):return False
        # NVML utilization covers a past sampling window, not current occupancy:
        # https://docs.nvidia.com/deploy/archive/R550/nvml-api/structnvmlUtilization__t.html
        # The phase-entry idle_guard still requires zero utilization. Boundary
        # clearance requires low live memory, no contexts, normal exit and raw proof.
        for line in apps['stdout'].splitlines():
            if not line.strip():continue
            parts=[x.strip() for x in line.split(',')]
            if len(parts)!=2 or not parts[1].isdigit() or not same_gpu_uuid(parts[0],parts[0]):return False
            if same_gpu_uuid(parts[0],device_uuid):return False
        return True
    except (KeyError,TypeError,ValueError):return False


def evidence_entry(path):
    path=Path(path)
    return {'file':path.name,'sha256':digest_bytes(path.read_bytes()),'value':json.loads(path.read_text())}


def resource_evidence_valid(record, directory=None):
    """Missing/unknown is never clean. Raw attachments are checked on offline reads."""
    try:
        study=record['study'];gpu=record['environment']['observed_gpu']['uuid']
        if study.get('resource_status')!='clear_at_worker_boundaries' or not study.get('run_id'):return False
        evidence=study['resource_evidence']
        for entry in evidence.values():
            if directory is not None:
                name=entry['file']
                if Path(name).name!=name:return False
                path=Path(directory)/name
                if digest_bytes(path.read_bytes())!=entry['sha256'] or json.loads(path.read_text())!=entry['value']:return False
        before=evidence['before']['value'];after=evidence['after']['value'];exit=evidence['worker_exit']['value']
        if not all(boundary_clear(x,gpu) and x['status']=='clear' for x in [before,after]):return False
        if (before['queries']['gpu']['stdout'].strip().split(',')[-1].strip()
            !=after['queries']['gpu']['stdout'].strip().split(',')[-1].strip()):return False
        if exit['returncode']!=0 or exit['timed_out'] is not False or exit['pid_in_supervisor_namespace']<=0:return False
        times=[before['started_utc'],before['finished_utc'],exit['started_utc'],exit['finished_utc'],
               after['started_utc'],after['finished_utc']]
        parsed=[datetime.fromisoformat(t) for t in times]
        if any(t.tzinfo is None for t in parsed) or parsed!=sorted(parsed):return False
        return True
    except (KeyError,TypeError,ValueError,OSError):return False
