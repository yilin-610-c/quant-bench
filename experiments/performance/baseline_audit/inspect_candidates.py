import re, json
from pathlib import Path
base=Path(__file__).resolve().parent.parent
for t in ('gemm','swiglu','kv4'):
 for i in (1,2,3):
  pf=base/'corpus-2'/f'{t}-run{i}/private/solution.json'
  if t=='kv4': assert json.load(open(pf)) == json.load(open(base/f'performance-p0/inputs/{i}.json'))
  print(t,i)
  for f in json.load(open(pf))['sources']:
   for ln,s in enumerate(f['content'].splitlines(),1):
    if re.search(r'(def |__global__|void run|<<<|\.empty|\.zero|memset|static (?!const)|synchro[n]|\.item|at::|copy_|cache(?![dD])|tl\.(dot|store)|mma\.sync|__dp4a|expf?\(|scales?\[|\breturn \w+\(|load_inline|torch\.[a-z]+\(|@triton|[a-z]+\[grid\]|cudaStream|asm[ (]|CUDAGuard|^\s*if \((M|N|K|I|m |n |k |i |seq|history))',s,re.I):
     print(ln,s[:141])
