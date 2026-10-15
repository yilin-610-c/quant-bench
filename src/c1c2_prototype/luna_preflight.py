"""Offline-only M9 preparation. Never opens credentials, HTTP or an SDK client."""
import argparse
import json
from pathlib import Path
from .api_gateway import SMOKE_MESSAGES,smoke_scope
from .api_gateway_bootstrap import luna_preflight,safe_config
from .spec import ROOT


def prepare(config):
    safe_config(config)
    return {'CODE_READY':'requires matching test/CI evidence','AUTHORIZED':False,'EXECUTED':False,
        'real_api_requests':0,'scope':smoke_scope(config),'cost_bound':luna_preflight(config),
        'messages':SMOKE_MESSAGES,'remaining':'separate execution approval, fresh official pricing and user account/FD checks'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/api_smoke_m9.json')
    args=p.parse_args();print(json.dumps(prepare(json.loads(args.config.read_text())),indent=2))


if __name__=='__main__':main()
