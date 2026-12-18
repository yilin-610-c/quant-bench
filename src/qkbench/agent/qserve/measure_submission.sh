#!/usr/bin/env bash
# Invoked by the operator over SSH. No model API key or SSH agent forwarding.
set -euo pipefail
umask 077
task=$1
split=$2
item=$3
weights=$4
cd frozen
dest=../sessions/$item
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
cat > "$dest/solution.json"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUDA_HOME=/usr/local/cuda-12.8 PATH="$HOME/miniconda3/envs/qkbench/bin:/usr/local/cuda-12.8/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=4 LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6)"
gpu=$(python - "$task" <<'PY'
import subprocess,xml.etree.ElementTree as ET
from qkbench.harness.gpu_state import inventory,idle
xml=subprocess.check_output(['nvidia-smi','-q','-x'],text=True,timeout=10)
choices=[i for i,(state,card) in enumerate(zip(inventory(xml),ET.fromstring(xml).findall("gpu"),strict=True))
         if "H100" in card.findtext("product_name","") and idle(state)]
import sys
preferred={"gemm":0,"swiglu":1,"kv4":2}[sys.argv[1]]
print(preferred if preferred in choices else choices[-1] if choices else "busy")
PY
)
if [[ "$gpu" == busy ]]; then exit 75; fi
export CUDA_VISIBLE_DEVICES="$gpu"
status=0
python -m qkbench.bench evaluate --task "benchmark/qserve_$task" --device cuda --weights "$HOME/$weights" \
  --workloads ../data --suite corpus-2 --split "$split" --solution "$dest/solution.json" \
  --out "$dest/records.jsonl" > "$dest/log" 2>&1 || status=$?
if grep -q 'selected H100 is unavailable' "$dest/log" ||
    grep -Eq 'GpuBusyError|GPU contention' "$dest/records.jsonl"; then exit 75; fi
if [[ $status -gt 1 || ! -s "$dest/records.jsonl" ]]; then tail -c 800 "$dest/log" >&2; exit 74; fi
gzip -c "$dest/records.jsonl"
