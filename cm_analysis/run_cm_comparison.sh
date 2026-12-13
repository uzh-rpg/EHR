#!/usr/bin/env bash
# Multi-subject CM comparison: baseline vs 2D CM vs 3D CM.
# Subjects are distributed across GPUs in parallel; runs within a subject are sequential.
#
# CM weight analysis:
#   loss_facial at convergence ≈ 5–15  (mean_L1 * 500)
#   IWE variance ≈ 5–30               (50k face events on 256×256)
#   cm_weight=0.005 → loss_cm ≈ 0.03  ← <1% of facial loss, negligible
#   cm_weight=0.5   → loss_cm ≈ 2.5   ← ~20% of facial loss, meaningful
#   cm_weight=2.0   → loss_cm ≈ 10    ← ~100% of facial loss, may overwhelm
#   Recommended range: 0.3–1.0

# ── Config ────────────────────────────────────────────────────────────────────
MIN_FREE_MIB=15000    # minimum free VRAM (MiB) to consider a GPU usable
CM_WEIGHT=1.0

DATA_BASE="/home/samuel/data/FINAL"
SUBJECTS=("4" "Alessandro" "Me" "Blink" "Mouth")

OUT_BASELINE="output-baseline"
OUT_CM_2D="output-cm2d-${CM_WEIGHT}"
OUT_CM_3D="output-cm3d-${CM_WEIGHT}"

LOG_DIR="${DATA_BASE}/cm_logs"
# ─────────────────────────────────────────────────────────────────────────────

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="${REPO_ROOT}/run_eft_spline_tracker.py"
cd "${REPO_ROOT}"

mkdir -p "${LOG_DIR}"

# Detect GPUs with enough free VRAM
mapfile -t GPUS < <(
    nvidia-smi --query-gpu=index,memory.free \
               --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v min="${MIN_FREE_MIB}" \
        '{ gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 >= min+0) print $1 }'
)

if [ ${#GPUS[@]} -eq 0 ]; then
    echo "ERROR: No GPUs found with >= ${MIN_FREE_MIB} MiB free. Aborting."
    nvidia-smi --query-gpu=index,memory.free,memory.total \
               --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' '{ printf "  GPU %s: %s / %s MiB free\n", $1, $2, $3 }'
    exit 1
fi

NUM_GPUS=${#GPUS[@]}

echo "============================================================"
echo "  EFT CM — 2D vs 3D Head-to-Head  (${#SUBJECTS[@]} subjects, ${NUM_GPUS} GPUs)"
echo "  GPUs: ${GPUS[*]}  |  CM weight: ${CM_WEIGHT}"
echo "  Logs: ${LOG_DIR}/"
echo "============================================================"

# ── Per-GPU worker ────────────────────────────────────────────────────────────
# Runs all subjects assigned to this GPU sequentially.
# Stdout/stderr go to a per-GPU log file so parallel output doesn't interleave.

run_subjects_on_gpu() {
    local GPU="$1"
    shift
    local SUBJECTS_ON_GPU=("$@")

    export CUDA_VISIBLE_DEVICES="${GPU}"

    for SUBJ in "${SUBJECTS_ON_GPU[@]}"; do
        DATA_DIR="${DATA_BASE}/${SUBJ}"
        SPLINE_CACHE="${DATA_DIR}/output/splines/spline_cache.pkl"
        COMMON="--data-dir ${DATA_DIR} --device cuda:0"

        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "  [GPU ${GPU}] Subject: ${SUBJ}"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

        if [ ! -d "${DATA_DIR}" ]; then
            echo "  [SKIP] Data dir not found: ${DATA_DIR}"
            continue
        fi

        # ── [1/3] Baseline (reuse if already exists) ─────────────────────────
        KF_DIR="${DATA_DIR}/${OUT_BASELINE}/flame_fitting"
        if ls "${KF_DIR}"/frame_*_fit_000.npz &>/dev/null; then
            echo "  >>> [1/3] BASELINE — reusing existing fits"
        else
            echo "  >>> [1/3] BASELINE → ${OUT_BASELINE}/"
            python "${SCRIPT}" ${COMMON} \
                --output-name "${OUT_BASELINE}" \
                --spline-cache "${SPLINE_CACHE}"
            if [ $? -ne 0 ]; then
                echo "  [ERROR] Baseline failed for ${SUBJ}, skipping."
                continue
            fi
        fi

        copy_kf() {
            local DST="$1/flame_fitting"
            mkdir -p "${DST}"
            rm -f "${DST}"/frame_*_fit_00[1-9].npz 2>/dev/null || true
            cp "${KF_DIR}"/frame_*_fit_000.npz "${DST}/" 2>/dev/null || true
            echo "      Shared $(ls "${DST}"/frame_*_fit_000.npz 2>/dev/null | wc -l) keyframes"
        }

        # ── [2/3] 2D CM ───────────────────────────────────────────────────────
        echo "  >>> [2/3] 2D CM (weight=${CM_WEIGHT}) → ${OUT_CM_2D}/"
        copy_kf "${DATA_DIR}/${OUT_CM_2D}"
        python "${SCRIPT}" ${COMMON} \
            --output-name "${OUT_CM_2D}" \
            --spline-cache "${SPLINE_CACHE}" \
            --cm-weight "${CM_WEIGHT}" \
            --cm-mode 2d
        [ $? -ne 0 ] && echo "  [ERROR] 2D CM failed for ${SUBJ}."

        # ── [3/3] 3D CM ───────────────────────────────────────────────────────
        echo "  >>> [3/3] 3D CM (weight=${CM_WEIGHT}) → ${OUT_CM_3D}/"
        copy_kf "${DATA_DIR}/${OUT_CM_3D}"
        python "${SCRIPT}" ${COMMON} \
            --output-name "${OUT_CM_3D}" \
            --spline-cache "${SPLINE_CACHE}" \
            --cm-weight "${CM_WEIGHT}" \
            --cm-mode 3d
        [ $? -ne 0 ] && echo "  [ERROR] 3D CM failed for ${SUBJ}."

        echo "  ✓ [GPU ${GPU}] ${SUBJ} done."
    done
}

export -f run_subjects_on_gpu
export DATA_BASE SCRIPT CM_WEIGHT OUT_BASELINE OUT_CM_2D OUT_CM_3D

# ── Distribute subjects round-robin across GPUs ───────────────────────────────
declare -a GPU_PIDS
for gpu_idx in "${!GPUS[@]}"; do
    GPU="${GPUS[$gpu_idx]}"
    subj_list=()
    for subj_idx in "${!SUBJECTS[@]}"; do
        if (( subj_idx % NUM_GPUS == gpu_idx )); then
            subj_list+=("${SUBJECTS[$subj_idx]}")
        fi
    done

    if [ ${#subj_list[@]} -eq 0 ]; then
        continue
    fi

    LOG="${LOG_DIR}/gpu${GPU}.log"
    echo "  GPU ${GPU} → subjects: ${subj_list[*]}  (log: ${LOG})"
    run_subjects_on_gpu "${GPU}" "${subj_list[@]}" > "${LOG}" 2>&1 &
    GPU_PIDS[$gpu_idx]=$!
done

echo ""
echo "  All GPU workers launched. Waiting for completion..."
echo "  Tail logs with:  tail -f ${LOG_DIR}/gpu*.log"
echo ""

# ── Wait for all GPU workers ──────────────────────────────────────────────────
FAILED=0
for gpu_idx in "${!GPU_PIDS[@]}"; do
    wait "${GPU_PIDS[$gpu_idx]}"
    code=$?
    GPU="${GPUS[$gpu_idx]}"
    if [ $code -ne 0 ]; then
        echo "  [WARN] GPU ${GPU} worker exited with code ${code}"
        FAILED=1
    else
        echo "  [DONE] GPU ${GPU} worker finished"
    fi
done

# ── Aggregate results into master CSV ────────────────────────────────────────
echo ""
echo ">>> Aggregating results across subjects..."
python - <<'PYEOF'
import json, csv, sys
from pathlib import Path

DATA_BASE = "/home/samuel/data/FINAL"
SUBJECTS  = ["4", "Alessandro", "Me", "Blink", "Mouth"]

rows = []
for subj in SUBJECTS:
    p = Path(DATA_BASE) / subj / "cm_results" / "results.json"
    if not p.exists():
        continue
    with open(p) as f:
        r = json.load(f)
    row = {
        "subject":      r.get("subject", subj),
        "cm_weight":    r.get("cm_weight"),
        "baseline_run": r.get("baseline_run"),
        "cm_run":       r.get("cm_run"),
    }
    for key, m in r.get("metrics", {}).items():
        short = key.split("/")[-1]
        row[f"baseline_{short}"] = m.get("baseline_median")
        row[f"cm_{short}"]       = m.get("cm_median")
        row[f"delta_pct_{short}"] = m.get("delta_pct")
        row[f"better_{short}"]   = m.get("better")
    rows.append(row)

if not rows:
    print("  No results.json files found yet.")
    sys.exit(0)

out = Path(DATA_BASE) / "cm_results_summary.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print(f"  Saved: {out}")
PYEOF

echo ""
echo "============================================================"
echo "  All subjects complete."
echo ""
echo "  Logs:      ${LOG_DIR}/gpu*.log"
echo "  Master CSV: ${DATA_BASE}/cm_results_summary.csv"
echo ""
echo "  Key metrics (check wandb or per-subject results.json):"
echo "    facial_error_px  — must not increase  (CM must not hurt landmarks)"
echo "    iwe_var_ratio    — should be >1.0      (higher = sharper events)"
echo "  Expect 3D ≥ 2D on iwe_var_ratio (exact warp vs linear approximation)"
echo "============================================================"

exit $FAILED
