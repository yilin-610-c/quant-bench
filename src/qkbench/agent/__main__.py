import argparse
from functools import partial
import json
from pathlib import Path
from .evaluator import Evaluator
from .model import ChatModel, FakeModel, load_config
from .pilot import load_pilot, run_batch
from .runner import run
from qkbench.harness.environment import ROOT


def main():
    p=argparse.ArgumentParser(description='Sequential reference agent; real API calls are opt-in')
    settings=p.add_mutually_exclusive_group(required=True)
    settings.add_argument('--config',type=Path)
    settings.add_argument('--pilot-config',type=Path)
    p.add_argument('--task',choices=['c1','c2'],default='c2')
    p.add_argument('--backend',choices=['local','h100'],default='local')
    p.add_argument('--gpu',type=int,help='Restrict evaluations to this GPU; otherwise use the pilot GPU list')
    p.add_argument('--feedback-level',choices=['minimal','standard'],default='standard')
    p.add_argument('--info-level',choices=['I0','I1','I2'],default='I0')
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--seconds',type=float,default=1800)
    p.add_argument('--token-budget',type=int,help='Optional cumulative token threshold; unlimited by default')
    p.add_argument('--cost-budget',type=float,help='Optional USD stopping threshold, checked after each response')
    p.add_argument('--eval-timeout',type=float,default=600)
    p.add_argument('--allow-dirty',action='store_true',help='Debug only; marks formal=false')
    p.add_argument('--output',type=Path,default=Path('results/agent_runs'))
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--fake-responses',type=Path,help='JSON list of scripted responses; no model API calls')
    group.add_argument('--allow-api',action='store_true')
    args=p.parse_args()
    pilot,text=load_pilot(args.pilot_config) if args.pilot_config else (None,None)
    backend=pilot['backend'] if pilot else args.backend
    if args.gpu is not None and args.gpu < 0:
        p.error('--gpu must be nonnegative')
    gpu=args.gpu
    config=load_config(ROOT/pilot['agent_config'] if pilot else args.config)
    replies=json.loads(args.fake_responses.read_text()) if args.fake_responses else None
    def model_factory():
        return FakeModel(replies) if replies is not None else ChatModel(config,allow_api=args.allow_api)
    evaluator=partial(Evaluator,backend=backend,gpu=gpu,gpus=pilot['gpus'] if pilot else None,
                      max_gpu_wait_seconds=pilot['max_gpu_wait_seconds'] if pilot else 7200,
                      call_timeout=pilot['call_timeout'] if pilot else 120)
    options=dict(output=args.output,allow_api=args.allow_api,allow_dirty=args.allow_dirty,gpu=gpu)
    if pilot:
        results=run_batch(pilot,text,model_factory,evaluator,config,**options)
    else:
        results=[run(model_factory(),evaluator,config,args.task,**options,backend=backend,
            rounds=args.rounds,seconds=args.seconds,token_budget=args.token_budget,cost_budget=args.cost_budget,
            feedback_level=args.feedback_level,info_level=args.info_level,eval_timeout=args.eval_timeout)]
    for directory,summary in results:
        print(directory)
        print(json.dumps(summary,ensure_ascii=False))
    return int(any(not summary['valid_for_analysis'] for _,summary in results))


if __name__ == '__main__': raise SystemExit(main())
