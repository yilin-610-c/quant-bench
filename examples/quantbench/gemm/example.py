from pathlib import Path
from safetensors.torch import load_file
from reference import run
x=load_file(str(Path(__file__).with_name("sample.safetensors")))
y=run(*(x[k] for k in ['A', 'qweight', 's2_zeros', 's2_scales', 's1_scales', 'ascales']))
print([tuple(t.shape) for t in (y if isinstance(y,tuple) else (y,))])
