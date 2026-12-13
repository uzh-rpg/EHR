"""
Analyse what CM weight is needed to have a meaningful effect.

Reads recent wandb runs and computes:
  - Typical loss_facial magnitude at convergence
  - Typical IWE variance magnitude
  - The cm_weight that puts CM loss at 5%, 20%, 100% of facial loss

Usage:
    python analyse_cm_weight.py
    python analyse_cm_weight.py --project EFT-tracking --entity samuel
"""

import argparse
import numpy as np
import wandb


WANDB_PROJECT = "EFT-tracking"
WANDB_ENTITY = None


def summarise_run(run):
    df = run.history()
    result = {}
    for col in ["pass2/loss_facial", "pass2/iwe_variance", "pass2/loss_cm",
                "pass2/facial_error_px", "pass2/iwe_var_ratio", "pass2/cm_n_face_events"]:
        if col in df.columns:
            vals = df[col].dropna().tolist()
            if vals:
                result[col] = vals
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=WANDB_PROJECT)
    parser.add_argument("--entity",  default=WANDB_ENTITY)
    parser.add_argument("--n-runs",  type=int, default=10,
                        help="How many recent runs to scan")
    args = parser.parse_args()

    api = wandb.Api()
    path = f"{args.entity}/{args.project}" if args.entity else args.project
    print(f"Fetching {args.n_runs} most recent runs from {path}...\n")

    runs = sorted(api.runs(path), key=lambda r: r.created_at, reverse=True)[:args.n_runs]

    facial_losses, iwe_vars, cm_weights = [], [], []

    for run in runs:
        hist = summarise_run(run)
        cm_w = run.config.get("cm_weight", 0.0)

        fl = hist.get("pass2/loss_facial", [])
        iv = hist.get("pass2/iwe_variance", [])
        cm_loss = hist.get("pass2/loss_cm", [])
        err_px = hist.get("pass2/facial_error_px", [])
        n_events = hist.get("pass2/cm_n_face_events", [])

        # Take final-quarter median as "converged" value
        def tail_med(vals, frac=0.25):
            tail = vals[max(0, int(len(vals) * (1 - frac))):]
            return np.median(tail) if tail else float("nan")

        fl_med  = tail_med(fl)
        iv_med  = tail_med(iv)
        err_med = tail_med(err_px)

        print(f"  Run: {run.name:<45}  cm_weight={cm_w:<6}")
        if not np.isnan(fl_med):
            print(f"    loss_facial (converged median): {fl_med:.4f}")
            facial_losses.append(fl_med)
        if not np.isnan(iv_med) and iv_med > 0:
            print(f"    iwe_variance (converged median): {iv_med:.4f}")
            iwe_vars.append(iv_med)
            cm_weights.append(cm_w)
        if cm_loss:
            print(f"    loss_cm (converged median):     {tail_med(cm_loss):.4f}")
        if not np.isnan(err_med):
            print(f"    facial_error_px (converged):    {err_med:.3f} px")
        if n_events:
            print(f"    face events used:               {int(tail_med(n_events)):,}")
        print()

    if not facial_losses or not iwe_vars:
        print("Not enough runs with pass2 data. Try --n-runs 20 or run the tracker first.")
        print("\nFalling back to analytical estimates:")
        facial_losses = [10.0]  # typical: mean_L1~0.01 * 500
        iwe_vars      = [15.0]  # typical: 50k events on 256×256

    fl_typical = np.median(facial_losses)
    iv_typical = np.median(iwe_vars)

    print("=" * 60)
    print(f"  Typical loss_facial (converged):  {fl_typical:.3f}")
    print(f"  Typical IWE variance:             {iv_typical:.3f}")
    print()
    print("  CM weight needed for each contribution level:")
    for pct in [1, 5, 20, 50, 100]:
        target_loss = fl_typical * pct / 100
        needed_w    = target_loss / iv_typical
        print(f"    {pct:3d}% of facial loss  →  cm_weight ≈ {needed_w:.4f}")
    print()
    print("  RECOMMENDATION:")
    w_10 = fl_typical * 0.10 / iv_typical
    w_30 = fl_typical * 0.30 / iv_typical
    print(f"    cm_weight = {w_10:.3f} – {w_30:.3f}  (10–30% of facial loss)")
    print(f"    cm_weight = 0.005 → {0.005 * iv_typical / fl_typical * 100:.2f}% of facial loss  (current default, too weak)")
    print("=" * 60)


if __name__ == "__main__":
    main()
