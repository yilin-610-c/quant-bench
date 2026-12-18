"""Use unchanged public packaging, isolated worker and development feedback from corpus-2."""
from pathlib import Path
from types import SimpleNamespace
import sys, os, json, time, traceback, re, concurrent.futures
from qkbench.agent.qserve import experiment as e
from qkbench.agent.qserve.study import choose, package, summarize, read, TASKS
from qkbench.bench.catalog import digest
from qkbench.bench.solution import Solution

ROOT=Path(__file__).resolve().parent
W=ROOT.parent/'corpus-2'
def get(p):return json.loads(p.read_text())
def work(item,task,step,original=None):
    d=item/('private' if step==3 else f's{step}')
    if (d/'summary.json').is_file():return
    part='holdout' if step==3 else 'dev'
    opts=SimpleNamespace(archive=ROOT,task=task,weights='qserve-r2-prototype/artifacts/weights',host=os.environ['QBENCH_SSH_ALIAS'],remote='workload-lab/corpus-2')
    anchors=read(W/f'anchors/{task}-official-{part}.jsonl')
    summarize(task,anchors,anchors,part)
    solution=None
    if step==3:
        best=get(item/'selection.json')
        if not best['best']:return
        solution=Solution.model_validate_json((item/f"s{best['best']}/solution.json").read_text())
        assert digest(solution.model_dump(mode='json'))==best['solution']
    elif original:
        solution=Solution.model_validate_json(original.read_text())
    else:
        if not (d/'reply.txt').exists():return
        try:
            solution=package(task,(d/'reply.txt').read_text())
        except (ValueError,SyntaxError) as err:
            (d/'package.log').write_text(str(err))
            summary=dict(eligible=False,formal=False,cold_us=None)
            info=dict(stage="packaging",error=type(err).__name__,detail="Return valid stand-alone source in the specified format; no external access.")
    if solution is not None:
        assert solution.definition==TASKS[task]
        if not (item/'start').is_file():(item/'start').write_text(str(time.time()))
        print('measure',item.name,step,flush=True)
        rows=read(d/'records.jsonl') if (d/'records.jsonl').exists() else e.measure(opts,item,step,solution,part)
        assert all(r['solution_digest']==digest(solution.model_dump(mode='json')) for r in rows)
        summary=summarize(task,rows,anchors,part)
        if step!=3:info=e.feedback(rows,anchors)
    print('result',item.name,step,summary['eligible'],summary.get('checked'),summary['cold_us'],flush=True)
    if step!=3:
        results=[get(item/'s1/summary.json'),summary] if step==2 else [summary]
        best=choose(results)
        e.put(d/'feedback.json',dict(submission=step,eligible=summary['eligible'],development=info,best_eligible_attempt=best,best_geomean_us=results[best-1]['cold_us'] if best else None,attempts_left=2-step,action='Optimize latency and preserve correctness. Return full replacement.'))
        if step==2:
            e.put(item/'selection.json',dict(best=best,attempts=2,solution=results[best-1]['solution'] if best else None,selected_at=time.time(),mode="GPT diagnostic"))
    e.put(d/'summary.json',summary)
def lane(task,step):
    for item in sorted((ROOT/'gpt').glob(task+'-gpt-*')):
        if step==3 and not (item/'selection.json').exists():continue
        try:work(item,task,step)
        except Exception:traceback.print_exc()
def recover():
    it=ROOT/'audit-recovered-swiglu'
    sub=it/'s1'
    sub.mkdir(parents=True,exist_ok=True)
    (sub/'reply.txt').write_bytes((W/'swiglu-run1/s1/reply.txt').read_bytes())
    work(it,'swiglu',1)
def prior():
    it=ROOT/'audit-original-kv4'
    (it/'s1').mkdir(parents=True,exist_ok=True)
    work(it,'kv4',1,ROOT.parent/'benchmark-inputs-1213/h100/pilot/new-s1.json')
if __name__=='__main__':
    if sys.argv[1]=='old': recover();prior()
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(lambda t:lane(t,int(sys.argv[1])),sys.argv[2:] or TASKS))
