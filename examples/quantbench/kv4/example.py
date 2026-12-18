from pathlib import Path
from safetensors.torch import load_file
from reference import run
x=load_file(str(Path(__file__).with_name("sample.safetensors")))
y=run(*(x[k] for k in ['QKV', 'PageIds', 'History', 'Cache']))
print([tuple(t.shape) for t in (y if isinstance(y,tuple) else (y,))])
