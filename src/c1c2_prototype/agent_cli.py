"""CPU-only integration entrypoint. Never invokes a model, HPC or CUDA."""
import argparse
import json
from pathlib import Path
from .agent_protocol import Budget,request
from .submission import snapshot,runtime_identity,evaluator_identity
from .results import source_hash,write_json
from .fixtures import group_witness,a8_witness
from .agent_evaluator import evaluate
from .isolation import probe
from .spec import digest_json


def dry_run(output):
    """Scripted provider; local source files only, not an agent/model trajectory."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    budget=Budget(output/'budget.json','fake-agent')
    budget.start()
    # The fake policy consumes only sanitized parent feedback, never result/targets.
    valid='''import numpy as np
class Candidate:
    backend='numpy'
    def __init__(self,device='cpu'):pass
    def prepare(self,w,static_spec):return w
    def run(self,w,task,inputs,Y):
        a=inputs['A'];Y[:]=0
        for k in range(a.shape[1]):
            q=(int(w.qW[0,k//2])>>(4*(k%2)))&15
            Y[:,0]+=a[:,k]*int(w.b[0,k//128])*(q-int(w.z[0,k//128]))*inputs['sA']*w.sW[0]
    def release(self,ctx):pass
'''
    sources=['invalid syntax !',valid.replace('Y[:]=0','Y[:]=1000'),valid,valid]
    records=[];selected=None
    for i,code in enumerate(sources):
        directory=output/f'proposal-{i}';directory.mkdir();(directory/'entry.py').write_text(code)
        manifest=snapshot(directory,output/f'snapshot-{i}','entry:Candidate')
        if i==3 and manifest['sha256']!=selected:raise ValueError('fake final changed source')
        f=group_witness(True);req=request('fake-agent',f'a{i}',f.task,manifest['sha256'],runtime_identity()['sha256'],evaluator_identity(),i==3)
        record,sanitized=evaluate(f,output/f'snapshot-{i}',manifest,req,output/f'evaluation-{i}',budget=budget)
        records.append({'attempt_id':req['attempt_id'],'submission_sha256':manifest['sha256'],
                        'feedback':sanitized,'feedback_sha256':digest_json(sanitized),
                        'source':'scripted; no model/API', 'final':i==3,
                        'model_id':None,'model_version':None,'provider':None,
                        'framework':'local scripted fake provider v2',
                        'tokens':{'status':'not_measured','value':None},
                        'cost':{'status':'not_measured','value':None}})
        if sanitized['execution_valid'] and sanitized['correctness']=='pass':selected=manifest['sha256']
    expected=['build_error','incorrect_numerical',None,None]
    passed=[r['feedback']['failure_category'] for r in records]==expected
    result={'version':'fake-agent-v2','status':'pass' if passed else 'fail','attempts':records,
            'gpu':{'status':'not_measured','value':None},'model':{'status':'not_executed','value':None},
            'isolation_scope':'local CPU only; not H100','final_source_unchanged':records[2]['submission_sha256']==records[3]['submission_sha256']}
    write_json(output/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['inspect-submission','isolation-check','evaluate-cpu','dry-run','test-ablation'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--submission',type=Path);parser.add_argument('--entrypoint',default='entry:Candidate')
    parser.add_argument('--trajectory',default='local-cpu');parser.add_argument('--attempt',default='attempt-0')
    parser.add_argument('--task',choices=['C1','C2'],default='C1')
    parser.add_argument('--dependencies',type=Path,help='JSON mapping of explicitly installed numpy/torch versions')
    parser.add_argument('--compile-config',type=Path,help='JSON compile settings, included in submission identity')
    parser.add_argument('--ledger',type=Path);parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    if args.action=='isolation-check':result=probe(args.output)
    elif args.action=='dry-run':result=dry_run(args.output)
    elif args.action=='test-ablation':
        from .agent_studies import ablation
        result=ablation(args.output)
    else:
        if not args.submission:parser.error('--submission is required')
        if args.action=='evaluate-cpu' and not args.ledger:parser.error('--ledger is required')
        budget=Budget(args.ledger,args.trajectory) if args.action=='evaluate-cpu' else None
        if budget:budget.start()
        root=args.output;root.mkdir(parents=True,exist_ok=False)
        deps=json.loads(args.dependencies.read_text()) if args.dependencies else None
        config=json.loads(args.compile_config.read_text()) if args.compile_config else None
        manifest=snapshot(args.submission,root/'submission',args.entrypoint,deps,config)
        write_json(root/'submission.json',manifest)
        if args.action=='inspect-submission':result=manifest
        else:
            f=group_witness(True) if args.task=='C1' else a8_witness()
            req=request(args.trajectory,args.attempt,f.task,manifest['sha256'],runtime_identity()['sha256'],evaluator_identity(),args.final)
            result,_=evaluate(f,root/'submission',manifest,req,root/'evaluation',budget=budget)
    print(json.dumps({'action':args.action,'status':result.get('status',result.get('correctness','recorded')),
                      'output':str(args.output)},indent=2))
    return 1 if result.get('status') in ('fail','blocked') or (args.action=='evaluate-cpu' and not result.get('execution_valid')) else 0


if __name__=='__main__':raise SystemExit(main())
