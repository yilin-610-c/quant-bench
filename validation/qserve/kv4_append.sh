#!/usr/bin/env bash
set -euo pipefail
umask 077
set --
source scripts/kv4_replay.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
for attempt in 1 2 3 4; do
    log=$(mktemp logs/append.XXXXXX)
    status=0
    timeout -k 5s 330s python -u scripts/kv4_append_probe.py >"$log" 2>&1 || status=$?
    if [[ $status -eq 0 ]]; then tail -1 "$log"; exit 0; fi
    if [[ $status -eq 75 ]] || grep -q GpuBusyError "$log"; then
        if [[ $attempt -lt 4 ]]; then sleep 8; continue; fi
    fi
    tail -22 "$log"
    exit "$status"
done
