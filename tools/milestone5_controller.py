"""Foreground M5 budget, including child imports/JIT and post-exit resource checks."""
import time
PROCESS_START=time.monotonic()
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import traceback
from c1c2_prototype.spec import ROOT,digest_bytes,digest_json
from c1c2_prototype.results import source_hash,write_json
from c1c2_prototype.study_fixtures import profile
from c1c2_prototype.measurement_study import bounded_command,process_guard,idle_guard


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['correctness','validate-instruments','compare'],required=True)
    p.add_argument('--execute-gpu',action='store_true');p.add_argument('--device-uuid');p.add_argument('--allocation-note')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--ledger',type=Path);p.add_argument('--fixtures',type=Path)
    p.add_argument('--cache-dir',type=Path);a=p.parse_args()
    if not a.execute_gpu:print('Prepared only; no GPU operation');return
    if not all([a.device_uuid,a.allocation_note,a.ledger,a.cache_dir]):p.error('Explicit device/allocation/ledger/cache-dir required')
    if a.phase in ('validate-instruments','compare') and not a.fixtures:p.error('--fixtures required')
    a.output=a.output.resolve();a.ledger=a.ledger.resolve();a.cache_dir=a.cache_dir.resolve()
    config_path=ROOT/'configs/measurement_study_m5.json';cfg=profile(config_path);identity=source_hash()
    controller_identity=digest_bytes(Path(__file__).read_bytes())
    ledger=json.loads(a.ledger.read_text()) if a.ledger.exists() else {
        'gpu_uuid':a.device_uuid,'max_seconds':1800,'used_seconds':0,'compiler_cache':str(a.cache_dir),'attempts':[]}
    if ledger['gpu_uuid']!=a.device_uuid or ledger['max_seconds']!=1800 or ledger['compiler_cache']!=str(a.cache_dir):
        raise RuntimeError('Allocation/budget/cache identity mismatch')
    if any(x['status']=='running' for x in ledger['attempts']):raise RuntimeError('Unsettled attempt; audit before execution')
    required={'correctness':[],'validate-instruments':['correctness'],'compare':['correctness','validate-instruments']}[a.phase]
    for phase in required:
        if not any(x['phase']==phase and x['status']=='passed' and x['source_sha256']==identity
                   and x['profile_sha256']==digest_json(cfg) and x['controller_source_sha256']==controller_identity for x in ledger['attempts']):
            raise RuntimeError('Current source/profile gate missing: '+phase)
    remaining=1800-ledger['used_seconds'];cap=remaining
    phase_cap={'correctness':900,'validate-instruments':300}.get(a.phase)
    if phase_cap is not None:
        cap=min(cap,phase_cap-sum(x.get('process_wall_seconds',0) for x in ledger['attempts'] if x['phase']==a.phase))
    if cap<=30:raise TimeoutError('Insufficient authorized budget for phase and cleanup')
    a.output.mkdir(parents=True,exist_ok=False);a.ledger.parent.mkdir(parents=True,exist_ok=True);a.cache_dir.mkdir(parents=True,exist_ok=True)
    entry={'phase':a.phase,'status':'running','source_sha256':identity,'profile_sha256':digest_json(cfg),
           'controller_source_sha256':controller_identity,'started_utc':datetime.now(timezone.utc).isoformat(),
           'allocation_note':a.allocation_note,'cache_files_before':len(list(a.cache_dir.rglob('*')))}
    ledger['attempts'].append(entry);write_json(a.ledger,ledger)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.device_uuid,PYTHONPATH=str(ROOT/'src'),TRITON_CACHE_DIR=str(a.cache_dir),
             PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    try:
        idle_guard(a.device_uuid,a.output/'resource_before.json')
        argv=[sys.executable,'-m','c1c2_prototype.measurement_study','--phase',a.phase,'--execute-gpu',
              '--device-uuid',a.device_uuid,'--allocation-note',a.allocation_note,'--ledger',str(a.ledger.with_name(a.ledger.stem+'_study.json')),
              '--profile',str(config_path),'--output',str(a.output/'study')]
        if a.fixtures:argv+=['--fixtures',str(a.fixtures.resolve())]
        if a.phase=='compare':argv+=['--weight-size','4096']
        bounded_command(argv,a.output/'command',cap-(time.monotonic()-PROCESS_START)-25,env)
        assert json.loads((a.output/'study/phase_result.json').read_text())['status']=='passed'
        entry['status']='passed'
    except BaseException as exc:
        entry.update(status='failed',reason=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc());raise
    finally:
        try:
            entry['resource_clear_after']=process_guard(a.device_uuid,a.output/'resource_after.json')
            if not entry['resource_clear_after']:entry['status']='failed'
        except BaseException as exc:entry.update(status='failed',resource_error=str(exc))
        elapsed=time.monotonic()-PROCESS_START;ledger['used_seconds']+=elapsed
        entry.update(process_wall_seconds=elapsed,finished_utc=datetime.now(timezone.utc).isoformat(),cache_files_after=len(list(a.cache_dir.rglob('*'))))
        write_json(a.ledger,ledger);write_json(a.output/'controller_result.json',entry);print(json.dumps(entry),flush=True)
    if entry['status']!='passed':raise RuntimeError('Phase resource condition failed')

if __name__=='__main__':main()
