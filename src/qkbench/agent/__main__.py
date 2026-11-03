import argparse
from functools import partial
import json
from pathlib import Path
from .evaluator import Evaluator
from .model import ChatModel, FakeModel, load_config
from .runner import run


def main():
    p=argparse.ArgumentParser(description='Sequential reference agent; real API calls are opt-in')
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--task',choices=['c1','c2'],default='c2')
    p.add_argument('--backend',choices=['local','h100'],default='local')
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--feedback-level',choices=['minimal','standard'],default='standard')
    p.add_argument('--info-level',choices=['I0','I1','I2'],default='I0')
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--seconds',type=float,default=1800)
    p.add_argument('--token-budget',type=int,help='Optional cumulative token threshold; unlimited by default')
    p.add_argument('--cost-budget',type=float,help='Optional USD stopping threshold, checked after each response')
    p.add_argument('--eval-timeout',type=float,default=600)
    p.add_argument('--output',type=Path,default=Path('results/agent_runs'))
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--fake-responses',type=Path,help='JSON list of scripted response strings; no network')
    group.add_argument('--allow-api',action='store_true')
    args=p.parse_args()
    config=load_config(args.config)
    model=FakeModel(json.loads(args.fake_responses.read_text())) if args.fake_responses else ChatModel(config,allow_api=args.allow_api)
    directory,summary=run(model,partial(Evaluator,backend=args.backend,gpu=args.gpu),config,args.task,
        output=args.output,rounds=args.rounds,seconds=args.seconds,token_budget=args.token_budget,
        cost_budget=args.cost_budget,feedback_level=args.feedback_level,info_level=args.info_level,eval_timeout=args.eval_timeout)
    print(directory)
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == '__main__': main()
