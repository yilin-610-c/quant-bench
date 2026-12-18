"""Extract Llama layer-0 projections before rotary embedding from local texts on CPU."""
from pathlib import Path
import json,hashlib,numpy as np,torch
from transformers import AutoConfig,AutoTokenizer,AutoModel
import logging
logging.getLogger('transformers').setLevel(logging.ERROR)
import os
src=Path(os.environ['QBENCH_LLAMA_MODEL'])
saved=Path('../llama-1213')
meta=json.loads((saved/'data/llama/identity.json').read_text())
for name,sha in meta['file_sha256'].items():
    if name.startswith("model-") and not name.startswith("model-00001"):
        continue
    h=hashlib.sha256()
    with (src/name).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            h.update(chunk)
    assert h.hexdigest()==sha
keys=['model.embed_tokens.weight','model.layers.0.input_layernorm.weight']+[
    f'model.layers.0.self_attn.{q}_proj.weight' for q in 'qkv']
index=json.loads((src/'model.safetensors.index.json').read_text())['weight_map']
assert all('model-00001' in index[k] for k in keys)
tok=AutoTokenizer.from_pretrained(src,local_files_only=True,trust_remote_code=False)
cfg=AutoConfig.from_pretrained(src,local_files_only=True)
cfg.num_hidden_layers=1
model,loading=AutoModel.from_pretrained(src,local_files_only=True,use_safetensors=True,dtype=torch.float32,
               config=cfg,output_loading_info=True,attn_implementation="eager")
assert not loading['missing_keys'] and not loading['mismatched_keys']
model.eval()
docs=[json.loads(x) for x in (saved/'articles.jsonl').read_text().splitlines()]
records=[]
for doc in docs:
    ids=tok(doc['text'],add_special_tokens=True)['input_ids']
    if len(ids)<67:continue
    layer=model.layers[0]
    with torch.no_grad():
        h=layer.input_layernorm(model.embed_tokens(torch.tensor(ids[:67])))
        v=torch.cat([getattr(layer.self_attn,k+'_proj')(h) for k in "qkv"],-1).half()
    assert v.shape==(67,6144) and v.isfinite().all()
    records.append((doc,v.numpy()))
assert any(d['split']=='dev' for d,v in records)
out=Path('data/projected')
out.mkdir()
with (out/'manifest.jsonl').open('x') as f:
    for doc,v in records:
        fn=doc["request_id"]+".npy"
        np.save(out/fn,v)
        info={k:doc[k] for k in ("request_id","document_id","split","corpus_revision")}
        print(json.dumps(dict(**info,shape=list(v.shape),file=fn,model=meta["model_revision"],layer=0,
                        role="pre_rope_qkv",sha256=hashlib.sha256(v.tobytes()).hexdigest())),file=f)
print("Verified layer 0 projection records",len(records))
