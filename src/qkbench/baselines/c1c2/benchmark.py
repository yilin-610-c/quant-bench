"""Researcher-only reproducible baseline sweep and separate profiler traces."""
import argparse
import csv
import importlib
import json
import time
from pathlib import Path
from statistics import median
import torch
from qkbench.harness.environment import environment
from qkbench.harness.evaluate import evaluate
from qkbench.harness.gpu_state import preflight
from qkbench.tasks.base import Workload
from qkbench.tasks.c1c2.fixtures import random_pair

BASELINES = ('torch_fp64', 'int8_online', 'int8_expanded', 'triton_w4',
             'triton_w4_tuned', 'fp16_dense_reference')
MS = (1,16,64,256)


def profile_kernels(events):
    kernels = sorted((e for e in events if e.get('cat') == 'kernel'),key=lambda e:e['ts'])
    spans = [e for e in events if e.get('cat') == 'user_annotation' and e.get('name','').startswith('baseline_run_')]
    correlations = {e.get('args',{}).get('correlation'): span['name']
                    for span in spans for e in events if e.get('cat') in ('cuda_runtime', 'cuda_driver')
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
    return observations


def profile(root, baselines=('triton_w4', 'int8_expanded', 'triton_w4_tuned'), tasks=('c2',), ms=MS):
    from torch.profiler import profile as profiler, ProfilerActivity, record_function
    from qkbench.harness.timing import Timer
    folder = root/'profile'
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for name in baselines:
        module = importlib.import_module(f'qkbench.baselines.c1c2.{name}')
        for task in tasks:
            for m in ms:
                f = random_pair((m,4096,4096),0)[0 if task == 'c1' else 1]
                w = {k:torch.tensor(v,device='cuda') for k,v in f.weight.arrays().items()}
                inputs = {k:torch.tensor(v,device='cuda') for k,v in f.calls[0].items()}
                out = torch.empty((m,4096),device='cuda')
                ctx = module.prepare(w,dict(task_id=task,M=m,N=4096,K=4096))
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
                path = folder/f'{task}-{name}-m{m}.json'
                trace.export_chrome_trace(str(path))
                observations = profile_kernels(json.loads(path.read_text())['traceEvents'])
                if not observations: raise RuntimeError(f'No correlated CUDA kernels in {path}')
                records.append(dict(task=task,baseline=name,M=m,trace=str(path),kernels=observations))
                module.release(ctx)
                print(f'profile {task} {name} M={m}',flush=True)
    (folder/'summary.json').write_text(json.dumps(dict(environment=environment('cuda'),records=records),indent=2))


def atomic_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False))
    pending.replace(path)


def identity(env):
    return {key: env[key] for key in ('commit', 'gpu', 'driver', 'versions')}


def jobs(check, baselines, tasks, ms):
    for repeat in range(1 if check else 3):
        order = baselines[repeat % len(baselines):] + baselines[:repeat % len(baselines)]
        for name in order:
            if check and name == 'fp16_dense_reference':
                continue
            for task in tasks:
                for split in (('dev', 'hidden') if check else ('dev',)):
                    for m in ((None,) if check else ms):
                        yield dict(repeat=repeat, baseline=name, task=task, split=split, M=m)


def successful(result, key, env):
    if result['summary'].get('execution_passed', result['summary'].get('passed')) is not True:
        return False
    if identity(result['environment']) != identity(env) or result['environment']['dirty']:
        return False
    if key['M'] is not None:
        return len(result['workloads']) == 1 and result['workloads'][0]['shape'] == [key['M'], 4096]
    return bool(result['cases'])


def load_result(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def sweep(root, check=False, baselines=BASELINES, tasks=('c1', 'c2'), ms=MS):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    env = environment('cuda')
    if env['dirty']:
        raise ValueError('Commit code before a resumable sweep; use profile for exploratory work')
    manifest = dict(schema_version=1, environment=identity(env), warmup=5, samples=60,
                    measurement_seed=0, correctness_seed=741, N=4096, K=4096)
    meta = root/'manifest.json'
    if meta.exists() and load_result(meta) != manifest:
        raise ValueError('Sweep commit/environment/settings changed; choose a new --output directory')
    path = root/('correctness.json' if check else 'measurements.json')
    if path.exists() and not meta.exists():
        raise ValueError('Legacy sweep index retained; choose a new --output directory')
    # Even a fully resumed measurement checks the currently selected GPU.
    if not check:
        atomic_json(root/'preflight.json', preflight())
    atomic_json(meta, manifest)
    index = json.loads(path.read_text()) if path.exists() else []
    plan = list(jobs(check, baselines, tasks, ms))
    durations, skipped = [], 0
    for number, key in enumerate(plan, 1):
        folder = root/'runs'/('-'.join(str(v) for v in key.values()))
        previous = next((row for row in index if all(row[k] == v for k, v in key.items())), None)
        candidates = ([root/previous['result_path']] if previous else [])
        # Recover a result saved immediately before an interrupted index update.
        candidates += sorted(folder.glob('*/result.json'), reverse=True)
        saved = next(((p, r) for p in candidates if (r := load_result(p)) and successful(r, key, env)), None)
        if saved:
            result_path, result = saved
            skipped += 1
            durations.append(result['elapsed_seconds'])
        else:
            eta = 'estimating' if not durations else f'{sum(durations)/len(durations)*(len(plan)-number+1)/60:.1f} min'
            print(f'[{number}/{len(plan)}] skipped={skipped} {key} remaining~{eta}', flush=True)
            started = time.monotonic()
            result = evaluate(key['task'], Path(__file__).with_name(key['baseline']+'.py'), key['split'],
                              seed=741 if check else 0, timeout=600, measure=not check, include_baselines=True,
                              output_dir=folder, cache_dir=root/'runs'/'.cache', progress=True,
                              workloads=None if check else [Workload(key['M'],4096,4096)],
                              perf_reference_only=key['baseline'] == 'fp16_dense_reference')
            durations.append(time.monotonic()-started)
            result_path = Path(result['result_path'])
        if previous:
            index.remove(previous)
        index.append(key | dict(result_path=str(result_path.relative_to(root)),
                                elapsed_seconds=result['elapsed_seconds']))
        atomic_json(path, index)
        if not successful(result, key, env):
            raise RuntimeError(f'Failed evaluation: {result_path}')
        print(f'[{number}/{len(plan)}] {"skip" if saved else "done"} {key}', flush=True)
    print(f'Complete: {len(plan)} evaluations, {skipped} skipped', flush=True)


def summarize(root, baselines=BASELINES, tasks=('c1','c2'), ms=MS):
    grouped, environments = {}, []
    for row in json.loads((root/'measurements.json').read_text()):
        if row['baseline'] not in baselines or row['task'] not in tasks or row['M'] not in ms:
            continue
        result = json.loads((root/row['result_path']).read_text())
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
    if len(rows) != len(baselines)*len(tasks)*len(ms): raise ValueError('Incomplete baseline matrix')
    with (root/'summary.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    (root/'environments.json').write_text(json.dumps(environments,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','measure','profile','summarize'])
    parser.add_argument('--output',type=Path,default=Path('artifacts/c1c2-baselines'))
    parser.add_argument('--baselines', nargs='+', choices=BASELINES+('cuda_naive',))
    parser.add_argument('--tasks', nargs='+', choices=('c1','c2'))
    parser.add_argument('--ms', nargs='+', type=int, default=list(MS))
    args = parser.parse_args()
    if any(m <= 0 for m in args.ms): parser.error('--ms must be positive')
    baselines = tuple(dict.fromkeys(args.baselines or (('triton_w4','int8_expanded','triton_w4_tuned') if args.action == 'profile' else BASELINES)))
    tasks = tuple(dict.fromkeys(args.tasks or (('c2',) if args.action == 'profile' else ('c1','c2'))))
    ms = tuple(dict.fromkeys(args.ms))
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        if args.action == 'profile':
            atomic_json(args.output/'preflight.json', preflight())
            profile(args.output, baselines, tasks, ms)
        elif args.action == 'summarize': summarize(args.output, baselines, tasks, ms)
        else: sweep(args.output, args.action == 'check', baselines, tasks, ms)
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, str(exc)+'\n')


if __name__ == '__main__': main()
