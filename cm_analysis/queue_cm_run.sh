#!/usr/bin/env bash
# Queue run_cm_comparison.sh to launch when a GPU has enough free memory.
# Polls nvidia-smi every POLL_SECS and launches on the first qualifying GPU.

# ── Config ────────────────────────────────────────────────────────────────────
MIN_FREE_MIB=20000      # minimum free VRAM in MiB (20GB — EFT needs ~15GB peak)
POLL_SECS=30            # how often to check (seconds)
GPU_OVERRIDE=""         # set to e.g. "2" to wait for a specific GPU only
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(dirname "$0")"
COMPARISON_SCRIPT="${SCRIPT_DIR}/run_cm_comparison.sh"

echo "============================================================"
echo "  EFT GPU Queue"
echo "  Waiting for a GPU with >= ${MIN_FREE_MIB} MiB free"
if [ -n "${GPU_OVERRIDE}" ]; then
    echo "  Watching GPU ${GPU_OVERRIDE} only"
else
    echo "  Watching all GPUs (will use first one free)"
fi
echo "  Polling every ${POLL_SECS}s  |  Started: $(date '+%H:%M:%S')"
echo "============================================================"

find_free_gpu() {
    while IFS=',' read -r idx free; do
        idx=$(echo "$idx" | tr -d ' ')
        free=$(echo "$free" | tr -d ' ')
        if [ -n "${GPU_OVERRIDE}" ] && [ "${idx}" != "${GPU_OVERRIDE}" ]; then
            continue
        fi
        if [ "${free}" -ge "${MIN_FREE_MIB}" ]; then
            echo "${idx}"
            return 0
        fi
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null)
    return 1
}

print_gpu_status() {
    echo ""
    echo "  $(date '+%H:%M:%S') GPU status:"
    nvidia-smi --query-gpu=index,memory.free,memory.total,utilization.gpu \
        --format=csv,noheader,nounits 2>/dev/null | \
    while IFS=',' read -r idx free total util; do
        idx=$(echo "$idx" | tr -d ' ')
        free=$(echo "$free" | tr -d ' ')
        total=$(echo "$total" | tr -d ' ')
        util=$(echo "$util" | tr -d ' ')
        free_gb=$(echo "scale=1; ${free}/1024" | bc)
        pct=$(echo "scale=0; ${free}*100/${total}" | bc)
        marker=""
        if [ -n "${GPU_OVERRIDE}" ] && [ "${idx}" = "${GPU_OVERRIDE}" ]; then
            marker=" <-- watching"
        fi
        echo "    GPU ${idx}: ${free_gb}GB free / $(echo "scale=1; ${total}/1024" | bc)GB  (${util}% util)${marker}"
    done
}

# Initial status
print_gpu_status

# Poll loop
while true; do
    GPU=$(find_free_gpu)
    if [ $? -eq 0 ]; then
        echo ""
        echo ">>> GPU ${GPU} has >= ${MIN_FREE_MIB} MiB free — launching!"
        echo ">>> $(date '+%Y-%m-%d %H:%M:%S')"
        echo ""

        # Patch CUDA_VISIBLE_DEVICES in the comparison script on-the-fly
        # (use sed to override the GPU without editing the file)
        export CUDA_VISIBLE_DEVICES="${GPU}"
        bash "${COMPARISON_SCRIPT}"
        EXIT_CODE=$?

        echo ""
        echo "============================================================"
        echo "  Run complete at $(date '+%H:%M:%S')  |  exit code: ${EXIT_CODE}"
        echo "============================================================"
        exit ${EXIT_CODE}
    fi

    echo -n "  $(date '+%H:%M:%S') No GPU free yet, retrying in ${POLL_SECS}s ..."
    sleep ${POLL_SECS}
    echo " checking..."
    print_gpu_status
done
