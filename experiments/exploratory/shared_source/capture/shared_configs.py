"""Read only public top-level config files. Run on the HPC host, CSV goes to stdout."""
import csv
import json
from pathlib import Path
import sys

NAMES = {
    "llama-3-8B", "Llama-3.1-8B", "Llama-3.2-1B-Instruct",
    "Qwen2.5-3B-Instruct", "Qwen3-0.6B", "Qwen3-1.7B",
    "opt-350m", "Mistral-7B-v0.3", "SmolLM2-1.7B", "opt-1.3b",
}
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["directory","type","layers","hidden","ffn","activation","tensor_files","config_quantized"])
import os
configs = sorted(Path(os.environ["QBENCH_MODEL_ROOT"]).glob("*/config.json"))
print("Top-level config count",len(configs),file=sys.stderr)
for file in configs:
    d=file.parent
    if d.name.lower() not in {n.lower() for n in NAMES}:
        continue
    c=json.loads(file.read_text())
    out.writerow([d.name,c["model_type"],c["num_hidden_layers"],c["hidden_size"],
                  c.get("intermediate_size",c.get("ffn_dim")),c.get("hidden_act",c.get("activation_function")),
                  len(list(d.glob("model*.safetensors")))+len(list(d.glob("pytorch_model*.bin"))),
                  bool(c.get("quantization_config"))])
