"""Load the verified layer slice through the original loader into H100 modules."""
import json
import runpy
import sys
import types
from pathlib import Path
from typing import Optional
import torch

from common import extract

root = Path(sys.argv[1]).resolve()
src = root/"original"
sys.path.insert(0,str(root/"build"))
import r1_qserve_g128

# The per-channel extension is imported by the upstream file but never called here.
backend = types.ModuleType("omniserve_backend")
sys.modules[backend.__name__] = backend
for suffix, module in [("qgemm_w4a8_per_group", r1_qserve_g128),
                       ("qgemm_w4a8_per_chn",types.ModuleType("unused_per_channel"))]:
    setattr(backend,suffix,module)
    sys.modules[f"omniserve_backend.{suffix}"] = module
linear = runpy.run_path(str(src/"w4a8_linear.py"))["W4A8OF16LinearDynamicInputScale"]
quant = runpy.run_path(str(src/"quant_config.py"))["QServeQuantConfig"]
ns = runpy.run_path(str(src/"weight_utils.py"))
load = extract(src,"llama_w4a8_unpad.py","load_weights",ns,parent="LlamaForCausalLM")
model = torch.nn.Module()
model.config = types.SimpleNamespace(**json.loads((root/"config.json").read_text()))
model.quant_config = quant(4)
model._column_parallel_layers = []
model._row_parallel_layers = ["o_proj","down_proj"]
model.model = torch.nn.Module()
block = torch.nn.Module()
model.model.layers = torch.nn.ModuleList([block])
block.self_attn = torch.nn.Module()
block.mlp = torch.nn.Module()
block.self_attn.o_proj = linear(4096,4096,False,128)
block.self_attn.qkv_proj = linear(4096,6144,False,128)
block.mlp.down_proj = linear(14336,4096,False,128)
load(model,str(root/"checkpoint"),load_format="pt")
rows = []
for label,layer in [("o_proj",block.self_attn.o_proj),("qkv_proj",block.self_attn.qkv_proj),
                    ("down_proj",block.mlp.down_proj)]:
    d = torch.load(root/f"{label}.pt",weights_only=True)
    row = {"layer":label,"buffers":{},"two_way_event_bridge":{}}
    for f,v in zip(("qweight","s2_zeros","s2_scales","s1_scales"),d["args"]):
        buf = getattr(layer,f)
        row["buffers"][f] = dict(shape=list(buf.shape),stride=list(buf.stride()),device=str(buf.device),
                                alignment=buf.data_ptr()%16,diff=int((buf.cpu()!=v).sum()))
    n,k = d["weight"].shape
    g = torch.Generator().manual_seed(1623+n+k)
    src_a = torch.randint(-127,128,(129,k),generator=g,dtype=torch.int8)
    t = (torch.rand(129,generator=g)*0.007+0.001).half()
    from h100 import MS,exact
    gold = exact(src_a,d["weight"],d["args"][-1],t)
    a,t = src_a.cuda(),t.cuda()
    for m in MS:
        x = torch.zeros_like(a[:m])
        y = torch.full((m,n),float("nan"),device="cuda",dtype=torch.half)
        side = torch.cuda.Stream()
        default = torch.cuda.default_stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            torch.cuda._sleep(50_000_000)
            x.copy_(a[:m])
            default.wait_stream(side)
            with torch.cuda.stream(default):
                layer(x,t[:m],None,y)
            side.wait_stream(default)
            consumed = y.clone()
            end = torch.cuda.Event()
            end.record()
        end.synchronize()
        row["two_way_event_bridge"][str(m)] = int((consumed.cpu()!=gold[:m]).sum())
    rows.append(row)
(root/"runtime.json").write_text(json.dumps(rows,indent=2))
