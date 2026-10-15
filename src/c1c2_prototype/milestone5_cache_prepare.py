"""Prime only compilation for measured shapes, with W/static descriptors, no activation values."""
import argparse,json
from pathlib import Path
from .spec import Weight,digest_bytes
from .fixtures import load_fixture
from .results import write_json
from .study_worker import initialize_backend
from .worker import stage_weight
from .triton_w4_candidate import TritonW4


def main():
    p=argparse.ArgumentParser();p.add_argument('--execute-gpu',action='store_true');p.add_argument('--device-uuid')
    p.add_argument('--fixtures',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.execute_gpu:print('Prepared only; no GPU operation');return
    if not all([a.device_uuid,a.fixtures,a.output]):p.error('Explicit device/fixtures/output required')
    observed=initialize_backend('cuda',a.device_uuid);index=json.loads((a.fixtures/'index.json').read_text());items=[]
    a.output.mkdir(parents=True,exist_ok=True)
    for item in index['cases']:
        if item['task']!='C1':continue
        path=a.fixtures/item['path'];assert digest_bytes(path.read_bytes())==item['sha256']
        f,_=load_fixture(path,dict(item,calls=1));c=TritonW4();ctx=None
        try:
            w=stage_weight(c,f.weight);ctx=c.prepare(w,dict(item['axes'],G=128))
            assert c.launch_calls==0
            directory=a.output/item['name'];directory.mkdir();c.save_artifacts(directory)
            items.append({'shape':item['axes'],'activation_values_received_by_prepare':False,
                          'run_calls':0,'compile_observations':c.compile_observations})
        finally:c.release(ctx)
    write_json(a.output/'compile_cache.json',{'status':'passed','observed_gpu':observed,'records':items,
               'scope':'cold compile/cache creation before comparison; W H2D and backend initialization excluded from run latency'})

if __name__=='__main__':main()
