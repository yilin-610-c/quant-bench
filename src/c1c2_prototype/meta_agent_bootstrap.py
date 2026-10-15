"""Standalone public-only Meta coordinator. No research-package import.

Runs inside its own network-disabled namespace. Generated source is data here;
only the trusted external evaluator may execute it, in a separate namespace.
"""
import functools
import json
import os
from pathlib import Path
import socket
import struct
import sys

WORK = Path('/work')


class IntegrationStop(BaseException):
    """Bypass upstream's broad Exception fallback; never silently synthesize code."""


def trace(event, **values):
    line = json.dumps(dict(event=event, pid=os.getpid(), **values), allow_nan=False) + '\n'
    fd = os.open(WORK/'calls.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try: os.write(fd, line.encode())
    finally: os.close(fd)


def read_exact(stream, length):
    chunks = bytearray()
    while len(chunks) < length:
        raw = stream.recv(length-len(chunks))
        if not raw: raise IntegrationStop('broker disconnected')
        chunks.extend(raw)
    return bytes(chunks)


def rpc(message):
    raw = json.dumps(message, allow_nan=False).encode()
    if len(raw) > 2**20: raise IntegrationStop('broker request exceeds limit')
    with socket.socket(socket.AF_UNIX) as stream:
        stream.settimeout(120)
        stream.connect('/broker/evaluator.sock')
        stream.sendall(struct.pack('!I', len(raw))+raw)
        size = struct.unpack('!I', read_exact(stream, 4))[0]
        if size > 16384: raise IntegrationStop('broker response exceeds limit')
        response = json.loads(read_exact(stream, size))
    if response.get('terminal'): raise IntegrationStop(response['terminal'])
    return response


GOOD = '''import numpy as np
class Candidate:
    backend='numpy'
    def __init__(self,device='cpu'): pass
    def prepare(self,w,static_spec): return w
    def run(self,w,task,inputs,Y):
        A=inputs['A']; Y[:]=0
        for n in range(Y.shape[1]):
            for k in range(A.shape[1]):
                q=(int(w.qW[n,k//2])>>(4*(k%2)))&15
                Y[:,n]+=A[:,k].astype(np.float32)*int(w.b[n,k//128])*(q-int(w.z[n,k//128]))*inputs['sA']*w.sW[n]
    def release(self,ctx): pass
'''

GOOD_C2 = '''import numpy as np
def quantize(x):
    x=x.astype(np.float32)
    a=np.max(np.abs(x),axis=1)
    s=np.divide(a,np.float32(127),dtype=np.float32)
    s=np.where(a==0,np.float32(1),s).astype(np.float32)
    u=np.divide(x,s[:,None],dtype=np.float32)
    return np.clip(np.rint(u),-127,127).astype(np.int8),s
class Candidate:
    backend='numpy'
    def __init__(self,device='cpu'):pass
    def prepare(self,w,static_spec):return w
    def run(self,w,task,inputs,Y):
        if task=='C2':a,s=quantize(inputs['X'])
        else:a,s=inputs['A'],inputs['sA']
        for m in range(Y.shape[0]):
            for n in range(Y.shape[1]):
                d=0
                for k in range(a.shape[1]):
                    q=(int(w.qW[n,k//2])>>(4*(k%2)))&15
                    d+=int(a[m,k])*int(w.b[n,k//128])*(q-int(w.z[n,k//128]))
                Y[m,n]=np.float32(float(d)*float(s[m])*float(w.sW[n]))
    def release(self,ctx):pass
'''


def mock_source(task,stage):
    if stage=='syntax':return 'class Candidate:\n    def broken(\n'
    good=GOOD_C2 if task=='C2' else GOOD
    if stage=='correct':return good
    if task=='C2':
        # Deliberate direct floating X consumption, not the target A8 function.
        return good.replace("a,s=quantize(inputs['X'])", "a,s=inputs['X'].astype(np.float64),np.ones(inputs['X'].shape[0],np.float32)").replace('int(a[m,k])','float(a[m,k])')
    return good.replace('Y[:]=0','Y[:]=1000')


GENERATION_TEMPLATE='''PUBLIC TASK / AUTHORITY:
{{ problem_description }}
VISIBLE TEST CONTEXT (not final authority):
{{ test_code }}
Return one fenced Python source file defining Candidate. Use the public lifecycle;
multiple kernels and legal Torch operations are allowed. Do not run generated tests.
'''
REFINEMENT_TEMPLATE='''PUBLIC TASK / AUTHORITY:
{{ problem_description }}
VISIBLE TEST CONTEXT:
{{ test_code }}
CURRENT CANDIDATE:
```python
{{ kernel_code }}
```
TRUSTED SANITIZED FEEDBACK:
{{ error_info.stderr }}
{{ history_context or '' }}
Return the corrected complete Candidate source in one fenced Python block.
'''


def install(config):
    sys.path[:0] = ['/upstream']
    # Imports may load SDK definitions if installed, but no real provider instance
    # or model registry is ever constructed. The isolated environment has no keys.
    import triton_kernel_agent.agent as agent_module
    import triton_kernel_agent.worker as worker_module
    import triton_kernel_agent.manager as manager_module
    from utils.providers.base import BaseProvider, LLMResponse

    class PublicPromptManager(agent_module.PromptManager):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # The pinned upstream templates ignore problem_description and
            # require kernel_function/forced fusion/Torch bans. Replace only
            # these task/format templates; preserve original render methods,
            # seed generation, history construction and refinement decisions.
            self.templates['kernel_generation']=self.env.from_string(GENERATION_TEMPLATE)
            self.templates['kernel_refinement']=self.env.from_string(REFINEMENT_TEMPLATE)
    agent_module.PromptManager=worker_module.PromptManager=PublicPromptManager

    class MockProvider(BaseProvider):
        fail_closed = True
        def _initialize_client(self): self.index = 0
        @property
        def name(self): return 'mock-v1'
        def is_available(self): return True
        def get_response(self, model_name, messages, **kwargs):
            rpc({'kind': 'generation_gate'})
            text = messages[-1]['content']
            refinement = 'PREVIOUS ATTEMPTS:' in text
            if config.get('scenario') == 'provider_failure':
                raise RuntimeError('scripted provider unavailable')
            if refinement:
                if 'incorrect_numerical' in text: code = mock_source(config.get('task','C1'),'correct')
                elif 'build_error' in text: code = mock_source(config.get('task','C1'),'numerical')
                else: raise IntegrationStop('expected sanitized feedback absent')
            else: code = mock_source(config.get('task','C1'),'syntax')
            trace('MockProvider.get_response', model=model_name, messages=messages,
                  sampling=kwargs, refinement=refinement, usage=None)
            return LLMResponse('```python\n'+code+'\n```', model_name, 'mock-v1', usage=None)
        def get_multiple_responses(self, model_name, messages, n=1, **kwargs):
            return [self.get_response(model_name, messages, **kwargs) for _ in range(n)]

    class GatewayProvider(BaseProvider):
        fail_closed=True
        def _initialize_client(self):pass
        @property
        def name(self):return 'trusted-gateway'
        def is_available(self):return True
        def get_response(self,model_name,messages,**kwargs):
            response=rpc({'kind':'model_request','model':model_name,'messages':messages})
            trace('GatewayProvider.get_response',model=model_name,messages=messages,
                  sampling=kwargs,usage=response.get('usage'))
            return LLMResponse(response['content'],model_name,'trusted-gateway',usage=response.get('usage'))
        def get_multiple_responses(self,model_name,messages,n=1,**kwargs):
            return [self.get_response(model_name,messages,**kwargs) for _ in range(n)]

    def factory(model, preferred_provider=None):
        if model != config['model_id']: raise IntegrationStop('unconfigured provider/model')
        return GatewayProvider() if config['provider']=='mock_http' else MockProvider()
    agent_module.get_model_provider = worker_module.get_model_provider = factory

    class AdaptedWorker(worker_module.VerificationWorker):
        def _validate_kernel_candidate(self, source):
            # The evaluator must reserve and classify syntax failures. Do not
            # execute/AST-validate candidate source in the Agent coordinator.
            return None
        def _single_verification_pass(self, source):
            response = rpc({'kind':'evaluate', 'files':{'entry.py':source},
                            'entrypoint':'entry:Candidate', 'dependencies':{}, 'compile_config':{}})
            feedback = response['feedback']
            trace('trusted_feedback_consumed', feedback=feedback)
            success = feedback['execution_valid'] and feedback['correctness']=='pass'
            return success, '', json.dumps(feedback, sort_keys=True), None
        def _run_test(self): raise IntegrationStop('upstream test executor forbidden')
    worker_module.VerificationWorker = AdaptedWorker

    def instrument(cls, name):
        original = getattr(cls, name)
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            trace(cls.__name__+'.'+name)
            return original(*args, **kwargs)
        setattr(cls, name, wrapped)
    for cls, names in [(agent_module.TritonKernelAgent,['generate_kernel','_generate_kernel_seeds']),
                       (manager_module.WorkerManager,['run_verification']),
                       (worker_module.VerificationWorker,['run','_refine_kernel','_log_round'])]:
        for name in names: instrument(cls,name)
    original_process = manager_module.worker_process
    @functools.wraps(original_process)
    def process(*args, **kwargs):
        trace('worker_process')
        try: return original_process(*args, **kwargs)
        except BaseException as exc:
            trace('worker_terminal', category=type(exc).__name__)
            raise
    manager_module.worker_process = process
    return agent_module.TritonKernelAgent


def main():
    config = json.loads((WORK/'config.json').read_text())
    if config['provider'] not in ('mock','mock_http'): raise IntegrationStop('direct real providers disabled')
    # These assertions run in the actual coordinator boundary, before upstream
    # import. Tests place canaries outside the mounted public/runtime closure.
    denied={p:Path(p).exists() for p in config['denied_paths']}
    with socket.socket(socket.AF_INET) as stream:
        stream.settimeout(.5)
        network_status=stream.connect_ex(('192.0.2.1',443))
    trace('coordinator_boundary', credential_present=any('KEY' in k or 'TOKEN' in k for k in os.environ),
          denied_paths_visible=denied, network_connect_errno=network_status,
          cuda_nodes=list(str(p) for p in Path('/dev').glob('nvidia*')))
    if any(denied.values()) or network_status==0:raise IntegrationStop('coordinator boundary failed')
    Agent = install(config)
    agent = Agent(num_workers=1,max_rounds=7,log_dir=str(WORK/'upstream-logs'),
                  model_name=config['model_id'],high_reasoning_effort=False)
    try:
        result = agent.generate_kernel((Path('/public')/'task.txt').read_text(),
            test_code=(Path('/public')/'visible_test.txt').read_text(), generate_default_test=False)
        if result['success']:
            # Parent selects by previously evaluated identity, never by this flag.
            result['final_feedback'] = rpc({'kind':'final', 'files':{'entry.py':result['kernel_code']},
                'entrypoint':'entry:Candidate','dependencies':{},'compile_config':{}})['feedback']
        (WORK/'agent_result.json').write_text(json.dumps(result,indent=2))
    finally: agent.cleanup()


if __name__=='__main__': main()
