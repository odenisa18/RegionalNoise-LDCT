#!/usr/bin/env bash
# run_on_free_gpu.sh - run a command on the GPU with the most free memory; retry if it fails.
#
# Shared cluster GPUs can be filled by other users ("CUDA out of memory"). All experiments are resumable
# (finished scans/folds are skipped), so retrying is safe.
#
# Usage (from the experiment folder, with the environment activated):
#   bash scripts/run_on_free_gpu.sh python run_experiments.py --exp E2R
#
# Optional variables:
#   MIN_MIB=20000   minimum free GPU memory (the detector peaks at ~15-20 GB)
#   INCERCARI=12    number of attempts
#   PAUZA=600       seconds between checks / attempts
#   LOG=...         log file (default: run_<date>.log in the current folder)
set -u
MIN_MIB=${MIN_MIB:-20000}
INCERCARI=${INCERCARI:-12}
PAUZA=${PAUZA:-600}
LOG=${LOG:-run_$(date +%Y%m%d_%H%M).log}
[ $# -gt 0 ] || { echo "usage: run_on_free_gpu.sh <command...>"; exit 2; }
command -v "$1" >/dev/null 2>&1 || {
    echo "command '$1' not found. Activate the Python environment first."; exit 2; }

placa_cu_loc() {
    # prints "index,free_memory" for the GPU with the most free memory
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | tr -d ' '
}

for ((i = 1; i <= INCERCARI; i++)); do
    while true; do
        best=$(placa_cu_loc)
        gpu=${best%,*}; free=${best#*,}
        [ "$free" -ge "$MIN_MIB" ] && break
        echo "$(date '+%F %T') no GPU with ${MIN_MIB} MiB free (best: GPU ${gpu}, ${free} MiB); waiting ${PAUZA} s" | tee -a "$LOG"
        sleep "$PAUZA"
    done
    echo "$(date '+%F %T') attempt ${i}/${INCERCARI} on GPU ${gpu} (${free} MiB free): $*" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then
        echo "$(date '+%F %T') DONE (exit 0)" | tee -a "$LOG"
        exit 0
    fi
    if [ "$rc" -eq 126 ] || [ "$rc" -eq 127 ]; then
        echo "$(date '+%F %T') command cannot be run (exit ${rc}); not retrying." | tee -a "$LOG"
        exit "$rc"
    fi
    echo "$(date '+%F %T') failed (exit ${rc}); retrying in ${PAUZA} s. If it always fails the same way, it is not memory: see the log." | tee -a "$LOG"
    sleep "$PAUZA"
done
echo "$(date '+%F %T') stopped after ${INCERCARI} attempts" | tee -a "$LOG"
exit 1
