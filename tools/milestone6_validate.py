"""Reproducible local CPU validation. No SSH, GPU worker, model or installation."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--real-isolation',action='store_true',help='Real local CPU namespaces; capability failure is not a pass')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if a.real_isolation:env['M6_REAL_ISOLATION']='1'
    else:env.pop('M6_REAL_ISOLATION',None)
    commands=[]
    if a.real_isolation:commands.append(('isolation',[sys.executable,'-m','c1c2_prototype.agent_cli','isolation-check','--output',str(out/'isolation')]))
    commands.append(('pytest',[sys.executable,'-m','pytest','-q','--basetemp',str(out/'pytest-data'),'--junitxml',str(out/'pytest.xml')]))
    commands.append(('diagnostic',[sys.executable,'-m','c1c2_prototype','--device','cpu','--suite','diagnostic','--output',str(out/'diagnostic')]))
    if a.real_isolation:commands.append(('fake-agent',[sys.executable,'-m','c1c2_prototype.agent_cli','dry-run','--output',str(out/'fake-agent')]))
    commands.append(('p2',[sys.executable,'-m','c1c2_prototype.agent_cli','test-ablation','--output',str(out/'p2')]))
    commands.append(('repository',[sys.executable,'tools/check_repository.py']))
    records=[]
    for name,argv in commands:
        record={'phase':name,'argv':argv,'cwd':str(ROOT),'started_utc':datetime.now(timezone.utc).isoformat()}
        start=time.monotonic()
        with (out/(name+'.stdout.log')).open('wb') as stdout,(out/(name+'.stderr.log')).open('wb') as stderr:
            run=subprocess.run(argv,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,timeout=1800)
        record.update(returncode=run.returncode,wall_seconds=time.monotonic()-start)
        records.append(record);(out/'commands.json').write_text(json.dumps(records,indent=2))
        print(name,record['returncode'],round(record['wall_seconds'],3),flush=True)
        if run.returncode:raise SystemExit(run.returncode)
    files={str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in out.rglob('*') if f.is_file() and not f.is_symlink()}
    (out/'manifest.json').write_text(json.dumps({'scope':'local CPU only','real_isolation_requested':a.real_isolation,
        'head_before':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'files':files,'status':'pass','gpu_executed':False,'model_executed':False},indent=2))


if __name__=='__main__':main()
