#!/usr/bin/env bash
# CM-only experiment: demonstrate CM as the sole gradient signal.
#
# For Blink [128-136] (known 22.6px blink deviation interval), we run:
#   1. baseline     — landmark-only, no CM (reuse keyframes from output-baseline if available)
#   2. cm-normal    — CM + landmarks (w=25, 3D)
#   3. cm-only      — CM ONLY for frames 128-136, no landmark loss (w=25, 3D)
#
# All three are run on GPU 3 (or GPU from $1) sequentially.
# Results go to wandb tagged "cm-only".

GPU=${1:-3}
DATA_BASE="/home/samuel/data/FINAL"
SUBJ="Blink"
DATA_DIR="${DATA_BASE}/${SUBJ}"
SPLINE="${DATA_DIR}/output/splines/spline_cache.pkl"
LOG_DIR="${DATA_BASE}/cm_logs"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="${REPO_ROOT}/run_eft_spline_tracker.py"

mkdir -p "${LOG_DIR}"
cd "${REPO_ROOT}"

CM_WEIGHT=25
CM_MODE="3d"
FRAMES="128-136"

copy_baseline_kf() {
    local OUT_NAME="$1"
    local SRC="${DATA_DIR}/output-baseline/flame_fitting"
    local DST="${DATA_DIR}/${OUT_NAME}/flame_fitting"
    mkdir -p "${DST}"
    rm -f "${DST}"/frame_*_intermediate_*.npz 2>/dev/null || true
    if ls "${SRC}"/frame_*_fit_000.npz &>/dev/null 2>&1; then
        cp "${SRC}"/frame_*_fit_000.npz "${DST}/"
        echo "  Copied $(ls "${DST}"/frame_*_fit_000.npz | wc -l) keyframes → ${OUT_NAME}"
    else
        echo "  No output-baseline keyframes found — will run Pass 1 from scratch"
    fi
}

run() {
    local OUT_NAME="$1" EXTRA_ARGS="$2"
    local LOG="${LOG_DIR}/cmonly_gpu${GPU}_${SUBJ}_${OUT_NAME}.log"

    echo ""
    echo "  ▶ [GPU ${GPU}] ${SUBJ}  → ${OUT_NAME}"
    copy_baseline_kf "${OUT_NAME}"

    CUDA_VISIBLE_DEVICES="${GPU}" python "${SCRIPT}" \
        --data-dir "${DATA_DIR}" \
        --output-name "${OUT_NAME}" \
        --spline-cache "${SPLINE}" \
        ${EXTRA_ARGS} \
        > "${LOG}" 2>&1

    local code=$?
    [ $code -eq 0 ] && echo "  ✓ Done → ${LOG}" || echo "  ✗ FAILED (${code}) → ${LOG}"
}

echo "============================================================"
echo "  CM-only Experiment — Blink [${FRAMES}]"
echo "  GPU ${GPU}: baseline → cm-normal → cm-only"
echo "  CM weight=${CM_WEIGHT}, mode=${CM_MODE}"
echo "  Logs: ${LOG_DIR}/cmonly_*.log"
echo "============================================================"

# 1. Baseline (no CM)
run "output-baseline" ""

# 2. CM + landmarks (normal CM run)
run "output-cm${CM_MODE}-${CM_WEIGHT}" \
    "--cm-weight ${CM_WEIGHT} --cm-mode ${CM_MODE}"

# 3. CM only for target frames (no landmarks in [128-136])
run "output-cmonly-${CM_MODE}-${CM_WEIGHT}-f${FRAMES}" \
    "--cm-weight ${CM_WEIGHT} --cm-mode ${CM_MODE} --cm-only-frames ${FRAMES}"

# 4. CM only for ALL frames
run "output-cmonly-${CM_MODE}-${CM_WEIGHT}-full" \
    "--cm-weight ${CM_WEIGHT} --cm-mode ${CM_MODE} --cm-only"

echo ""
echo "============================================================"
echo "  All runs complete."
echo "  Compare in wandb: filter by tag 'cm-only' or group 'Blink'"
echo "============================================================"
