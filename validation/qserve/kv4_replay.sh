#!/usr/bin/env bash
# From a separate study folder with the read-only corpus-2 archive next to it.
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/../corpus-2/frozen/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_HOME=/usr/local/cuda-12.8 PATH="$HOME/miniconda3/envs/qkbench/bin:/usr/local/cuda-12.8/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=4 LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6)"
mkdir -p logs raw
for prog in "$@"; do
    if test -f "raw/$prog/complete.json"; then continue; fi
    args=(--program "$prog")
    if test "$prog" = trace; then args=(--trace); fi
    for try in 0 1 2 3; do
        log=$(mktemp "logs/$prog.XXXXXX")
        code=0
        timeout -k 5s 650s python -u scripts/kv4_replay.py ../corpus-2 "$PWD" "${args[@]}" >"$log" 2>&1 || code=$?
        if test "$code" = 0; then tail -1 "$log"; break; fi
        if test "$code" = 75 || grep -Eq 'GpuBusyError|selected H100 is unavailable|GPU contention' "$log"; then
            if test "$try" -lt 3; then sleep 8; continue; fi
        fi
        tail -c 480 "$log"; exit "$code"
    done
done
