"""CPU checkpoint -> upstream load_weights -> registered buffers -> independent decode."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch

from common import definitions, epilogue, scalar, upstream

FIELDS = ("qweight", "s2_zeros", "s2_scales", "s1_scales")


def validate(root, out, design):
    linear, load, ns = upstream(root)
    reference = definitions(design)
    tensors = torch.load(out/"layer.pt", weights_only=True)
    config = SimpleNamespace(**json.loads((out/"config.json").read_text()))
    ns["hf_model_weights_iterator"] = lambda *args: iter(tensors.items())
    sd = {}
    result = {}
    layers = {}
    for name,n,k,stem in (("o_proj",4096,4096,"self_attn"), ("qkv_proj",6144,4096,"self_attn"),
                          ("down_proj",4096,14336,"mlp")):
        layer = linear(k,n,False,128,"cpu")
        for suffix in FIELDS:
            sd[f"model.layers.0.{stem}.{name}.{suffix}"] = getattr(layer,suffix)
        layers[name] = layer
    model = SimpleNamespace(state_dict=lambda:sd, config=config, quant_config=None,
                            _column_parallel_layers=[], _row_parallel_layers=["o_proj","down_proj"])
    load(model,"sliced checkpoint")
    for name,layer in layers.items():
        q,z,s,c = (getattr(layer,x) for x in FIELDS)
        n, half_k = q.shape
        k = 2*half_k
        stem = "mlp" if name == "down_proj" else "self_attn"
        components = ("q_proj","k_proj","v_proj") if name=="qkv_proj" else (name,)
        for field in FIELDS:
            shards = [tensors[f"model.layers.0.{stem}.{p}.{field}"] for p in components]
            assert torch.equal(getattr(layer,field),torch.cat(shards,dim=int(field.startswith("s2_"))))
        codes,w = scalar(out/"scalar.so",q,s,z)
        a = torch.randint(-127,128,(7,k),generator=torch.Generator().manual_seed(5531),dtype=torch.int8)
        token = torch.arange(1,8).half()/256
        y = reference(a,q,z,s,c,token)
        gold = epilogue(a.long()@w.long().T,c,token)
        assert torch.equal(gold,y)
        # Check all possible producer zero points for each actual group.
        order = torch.arange(n)
        meta = order//32*32+order%8*4+order%32//16*2+order%16//8
        scale = s[:,meta].T.int() & 255
        off = z[:,meta].T.int() & 255
        groups = codes.view(n,k//128,128)
        lo,hi = groups.amin(-1).int(),groups.amax(-1).int()
        match = torch.zeros_like(scale)
        zero = torch.zeros_like(scale)
        for zp in range(16):
            ok = ((-zp*scale & 255)==off) & ((lo-zp)*scale >= -128) & ((hi-zp)*scale <= 127)
            zero[ok] = zp
            match += ok
        invalid = (match==0) | (hi*scale>255) | (scale==0)
        summary = dict(shape=[n,k], groups=scale.numel(), invalid=int(invalid.sum()),
                       no_z=int((match==0).sum()), multi_z=int((match>1).sum()), max_qs=int((hi*scale).max()),
                       scales=[int(scale.min()),int(scale.max())], codes=[int(lo.min()),int(hi.max())],
                       weight=[int(w.min()),int(w.max())], nonpositive_s1=int((c<=0).sum()),
                       nonfinite_s1=int((~c.isfinite()).sum()), outputs=y.numel(),
                       strides={f:list(getattr(layer,f).stride()) for f in FIELDS},
                       alignment={f:getattr(layer,f).data_ptr()%16 for f in FIELDS})
        # Reconstruct one admissible fake-quant preimage and replay upstream packing.
        # This cannot authenticate the historical calibration or original float weights.
        if not invalid.any() and (c>0).all():
            errors = {f:0 for f in FIELDS}
            for b in range(0,n,64):
                sl = slice(b,b+64)
                fake = torch.nn.Linear(k,64,bias=False,dtype=torch.float16)
                fake.weight.data = w[sl].half()*c[sl,None]
                new = linear.from_linear(fake,4,128,s1_scale=c[sl],s2_scale=scale[sl],zeros=zero[sl])
                for f in FIELDS:
                    old = getattr(layer,f)
                    expected = old[:,sl] if f.startswith("s2_") else old[sl]
                    errors[f] += int((getattr(new,f)!=expected).sum())
            summary["repack_diff"] = errors
        result[name] = summary
        torch.save(dict(args=[q,z,s,c],weight=w),out/f"{name}.pt")
    (out/"layers.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    import sys
    torch.set_num_threads(4)
    validate(*(Path(x) for x in sys.argv[1:]))
