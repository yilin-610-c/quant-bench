"""Researcher-only reproducible baseline sweep and separate profiler traces."""
import argparse
import csv
import importlib
import json
from pathlib import Path
from statistics import median
import torch
from qkbench.harness.environment import environment
from qkbench.harness.evaluate import evaluate
from qkbench.tasks.base import Workload
from qkbench.tasks.c1c2.fixtures import random_pair

BASELINES = ('torch_fp64', 'int8_online', 'int8_expanded', 'triton_w4',
             'triton_w4_tuned', 'fp16_dense_reference')
MS = (1,16,64,256)


def profile(root):
    from torch.profiler import profile as profiler, ProfilerActivity, record_function
    from qkbench.harness.timing import Timer
    folder = root/'profile'
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ('triton_w4','int8_expanded'):
        module = importlib.import_module(f'qkbench.baselines.c1c2.{name}')
        for m in MS:
            f = random_pair((m,4096,4096),0)[1]
            w = {k:torch.tensor(v,device='cuda') for k,v in f.weight.arrays().items()}
            inputs = {k:torch.tensor(v,device='cuda') for k,v in f.calls[0].items()}
            out = torch.empty((m,4096),device='cuda')
            ctx = module.prepare(w,dict(task_id='c2',M=m,N=4096,K=4096))
            timer = Timer('cuda',True)
            for _ in range(5): module.run(ctx,inputs,out)
            timer.warm_device()
            torch.cuda.synchronize()
            with profiler(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
                # Flush outside each annotated run; profiler durations are diagnostic only.
                for i in range(3):
                    timer.flush.zero_()
                    with record_function(f'baseline_run_{i}'):
                        module.run(ctx,inputs,out)
                torch.cuda.synchronize()
            path = folder/f'{name}-m{m}.json'
            trace.export_chrome_trace(str(path))
            events = json.loads(path.read_text())['traceEvents']
            kernels = sorted((e for e in events if e.get('cat') == 'kernel'),key=lambda e:e['ts'])
            spans = [e for e in events if e.get('name','').startswith('baseline_run_')]
            correlations = {e.get('args',{}).get('correlation'): span['name']
                            for span in spans for e in events if e.get('cat') == 'cuda_runtime'
                            and span['ts'] <= e['ts'] < span['ts'] + span['dur']}
            ends, observations = {}, []
            for event in kernels:
                run = correlations.get(event.get('args',{}).get('correlation'))
                if run is None: continue  # exclude L2 flush and profiler bookkeeping
                end = ends.get(run)
                observations.append(dict(name=event['name'],us=event['dur'],
                                         run=run,
                                         gap_before_us=None if end is None else max(0,event['ts']-end)))
                ends[run] = max(end or 0,event['ts']+event['dur'])
            if not observations: raise RuntimeError(f'No correlated CUDA kernels in {path}')
            records.append(dict(baseline=name,M=m,trace=str(path),kernels=observations))
            module.release(ctx)
            print(f'profile {name} M={m}',flush=True)
    (folder/'summary.json').write_text(json.dumps(dict(environment=environment('cuda'),records=records),indent=2))


def sweep(root, check=False):
    index = []
    path = root/('correctness.json' if check else 'measurements.json')
    # Explicit resume avoids replacing successful independent observations.
    if path.exists(): index = json.loads(path.read_text())
    rounds = 1 if check else 3
    for repeat in range(rounds):
        order = BASELINES[repeat:] + BASELINES[:repeat]
        for name in order:
            if check and name == 'fp16_dense_reference': continue
            for task in ('c1','c2'):
                for split in (('dev','hidden') if check else ('dev',)):
                    key = dict(repeat=repeat,baseline=name,task=task,split=split)
                    previous = next((row for row in index if all(row[k] == v for k,v in key.items())), None)
                    if previous:
                        saved = json.loads(Path(previous['result_path']).read_text())['summary']
                        if saved.get('execution_passed',saved['passed']): continue
                        index.remove(previous)  # retry failures; never replace successful observations
                    result = evaluate(task,Path(__file__).with_name(name+'.py'),split,seed=741 if check else 0,
                                      timeout=600,measure=not check,output_dir=root/'runs',progress=True,
                                      workloads=[Workload(m,4096,4096) for m in MS],
                                      perf_reference_only=name == 'fp16_dense_reference')
                    index.append(key | dict(result_path=result['result_path']))
                    path.write_text(json.dumps(index,indent=2))
                    print(key,result['summary'],flush=True)
                    if not result['summary'].get('execution_passed',result['summary']['passed']):
                        raise RuntimeError(f'Failed evaluation: {result["result_path"]}')


def summarize(root):
    grouped, environments = {}, []
    for row in json.loads((root/'measurements.json').read_text()):
        result = json.loads(Path(row['result_path']).read_text())
        if result['environment'] not in environments: environments.append(result['environment'])
        for w in result['workloads']:
            if not w.get('execution_passed', w['passed']): raise ValueError('Failed observation')
            key = (row['task'],row['baseline'],w['shape'][0])
            grouped.setdefault(key,[]).append((row,w))
    rows = []
    for (task,name,m), observations in sorted(grouped.items()):
        if len(observations) != 3 or len({r['repeat'] for r,w in observations}) != 3:
            raise ValueError('Three independent evaluations required')
        row = dict(task=task,baseline=name,M=m,N=4096,K=4096,repeats=3)
        for field, values in dict(run_us=[w['timing']['gpu']['median_us'] for r,w in observations],
                                  sol_ratio=[w['sol_ratio'] for r,w in observations],
                                  prepare_ms=[w['prepare']['wall_us']/1000 for r,w in observations],
                                  prepared_bytes=[w['memory']['prepared_extra_bytes'] for r,w in observations],
                                  run_peak_bytes=[w['memory']['run_extra_peak_bytes'] for r,w in observations]).items():
            for label, fn in [('median',median),('min',min),('max',max)]:
                row[f'{field}_{label}'] = None if any(v is None for v in values) else fn(values)
        row['result_paths'] = json.dumps([r['result_path'] for r,w in observations])
        rows.append(row)
    if len(rows) != 48: raise ValueError('Incomplete baseline matrix')
    with (root/'summary.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    (root/'environments.json').write_text(json.dumps(environments,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','measure','profile','summarize'])
    parser.add_argument('--output',type=Path,default=Path('artifacts/c1c2-baselines'))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.action == 'profile': profile(args.output)
    elif args.action == 'summarize': summarize(args.output)
    else: sweep(args.output,args.action == 'check')


if __name__ == '__main__': main()
