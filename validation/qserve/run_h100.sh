#!/usr/bin/env bash
set -eu
# Run from the private build/data directory on the shared node.
export PATH="$HOME/miniconda3/envs/qkbench/bin:/usr/local/cuda-12.8/bin:$PATH"
export LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6)"
export CUDA_VISIBLE_DEVICES="${GPU_INDEX:?select an idle card}"
export OMP_NUM_THREADS=4
idle() {
    test -z "$(nvidia-smi -i "$GPU_INDEX" --query-compute-apps=pid --format=csv,noheader)"
    test "$(nvidia-smi -i "$GPU_INDEX" --query-gpu=utilization.gpu --format=csv,noheader,nounits)" = 0
}
for mode in "$@"; do
    idle
    case "$mode" in
        memcheck) PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck --padding 64 --error-exitcode 41 --log-file sanitizer.log python h100.py . memcheck > memcheck.log 2>&1 ;;
        synccheck) compute-sanitizer --tool synccheck --error-exitcode 42 --log-file synccheck.log python h100.py . synccheck > synccheck-run.log 2>&1 ;;
        runtime) python runtime_gpu.py . > runtime.log 2>&1 ;;
        calibration) python numerical_gpu.py . > calibration.log 2>&1 ;;
        *) python h100.py . "$mode" > "$mode.log" 2>&1 ;;
    esac
done
