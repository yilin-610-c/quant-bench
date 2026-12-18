"""Offline Llama-3 and Qwen2.5 FFN capture. Local snapshot identity is not an upstream release tag."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE if (HERE/"capture.py").exists() else HERE.parent/"shared_source"/"capture"))
from capture import write_run


def snapshot(model):
    index=json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    files={"config.json","tokenizer.json","tokenizer_config.json",
           "model.safetensors.index.json",*index.values()}
    files.update(name for name in ("merges.txt","vocab.json","special_tokens_map.json")
                 if (model/name).is_file())
    hashes={}
    for name in sorted(files):
        if Path(name).name!=name:
            raise ValueError("Only a flat local checkpoint is supported")
        h=hashlib.sha256()
        with (model/name).open("rb") as f:
            for v in iter(lambda:f.read(8*1024*1024),b""):
                h.update(v)
        hashes[name]=h.hexdigest()
    revision=hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return {"model_id":"local/"+model.name,"model_revision":"local-sha256-"+revision,
            "file_sha256":hashes}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",type=Path)
    ap.add_argument("requests",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("Run CPU-only with CUDA_VISIBLE_DEVICES empty")
    import torch,transformers
    from transformers import AutoTokenizer,AutoModel
    args.out.mkdir(mode=0o700,exist_ok=False)
    start=time.monotonic()
    ident=snapshot(args.model)
    (args.out/"identity.json").write_text(json.dumps(ident,indent=2))
    print("Local snapshot recorded",ident["model_revision"],flush=True)
    config=dict(local_files_only=True,trust_remote_code=False)
    tokenizer=AutoTokenizer.from_pretrained(args.model,**config)
    model=AutoModel.from_pretrained(args.model,torch_dtype=torch.float32,
               attn_implementation="eager",use_safetensors=True,**config).eval()
    c=model.config
    qwen=c.model_type=="qwen2"
    expected=("qwen2",2048,11008,36,"silu","eager") if qwen else ("llama",4096,14336,32,"silu","eager")
    if (c.model_type,c.hidden_size,c.intermediate_size,c.num_hidden_layers,c.hidden_act,
        c._attn_implementation)!=expected or (not qwen and tokenizer.bos_token_id!=128000):
        raise ValueError("Unexpected model snapshot")
    print("Loaded CPU FP32 model, starting 8 requests",flush=True)
    spec=argparse.Namespace(model_id=ident["model_id"],revision=ident["model_revision"],
          requests=args.requests,layers=[0,18,35] if qwen else [0,16,31],prefill_tokens=32,decode_steps=4,output=args.out/"captures")
    count=write_run(spec,model,tokenizer,f"torch {torch.__version__} cpu / transformers {transformers.__version__}")
    if count!=48:
        raise ValueError("Incomplete run")
    print(count,"records. Elapsed wall seconds including snapshot verification",round(time.monotonic()-start,1))


if __name__=="__main__":
    main()
