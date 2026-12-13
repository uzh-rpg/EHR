"""
Compare a baseline vs CM wandb run from the EFT-tracking project.

Usage:
    # Auto-detect the two most recent runs (latest baseline + latest CM):
    python compare_cm_runs.py

    # Or specify run names/IDs explicitly:
    python compare_cm_runs.py --baseline quirky-face-4-1234 --cm snappy-face-4-5678-cm0.005

    # Specify subject (for auto-detect by subject) and output dir:
    python compare_cm_runs.py --subject Me --out-dir /home/samuel/data/FINAL/Me/cm_results
"""

import argparse
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import wandb


WANDB_PROJECT = "EFT-tracking"
WANDB_ENTITY = None  # set to your username if needed, e.g. "samuel"

METRICS = [
    ("pass2/facial_error_px",  "Facial landmark error (px)",  "lower is better",  True),
    ("pass2/loss_facial",      "Facial loss",                 "lower is better",  True),
    ("pass2/iwe_variance",     "IWE variance",                "higher is better", False),
    ("pass2/iwe_var_ratio",    "IWE var ratio (final/init)",  ">1 means CM helps",False),
    ("pass2/cm_n_face_events", "Face events used by CM",      "coverage check",   False),
]


def fetch_runs(api, project, entity, baseline_name, cm_name, subject=None):
    path = f"{entity}/{project}" if entity else project
    runs = api.runs(path)
    run_map = {r.name: r for r in runs}

    if baseline_name and cm_name:
        if baseline_name not in run_map:
            sys.exit(f"Run not found: {baseline_name}")
        if cm_name not in run_map:
            sys.exit(f"Run not found: {cm_name}")
        return run_map[baseline_name], run_map[cm_name]

    # Auto-detect: most recent completed run (>100 steps) with cm_enabled=False / True
    sorted_runs = sorted(runs, key=lambda r: r.created_at, reverse=True)

    def matches_subject(r):
        if subject is None:
            return True
        return r.config.get("subject", "") == subject or subject in r.name

    baseline = next((r for r in sorted_runs
                     if r.config.get("cm_enabled") == False
                     and r.summary.get("_step", 0) > 100
                     and matches_subject(r)), None)
    cm_run   = next((r for r in sorted_runs
                     if r.config.get("cm_enabled") == True
                     and r.summary.get("_step", 0) > 100
                     and matches_subject(r)), None)

    if baseline is None or cm_run is None:
        print("Available runs:")
        for r in sorted_runs[:10]:
            print(f"  {r.name}  (cm_enabled={r.config.get('cm_enabled', '?')}, "
                  f"subject={r.config.get('subject', '?')})")
        sys.exit("Could not auto-detect runs. Use --baseline and --cm to specify.")

    return baseline, cm_run


def get_history(run, keys):
    """Return a dict of {key: list_of_values} for a run."""
    df = run.history()  # fetch everything; filtering by key can return empty df
    result = {}
    for k in keys:
        if k in df.columns:
            vals = df[k].dropna().tolist()
            result[k] = vals
    return result


def download_iwe_images(run, out_dir: Path):
    """Download iwe_before/iwe_after media from a wandb run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for file in run.files():
        if "iwe_before" in file.name or "iwe_after" in file.name:
            dest = out_dir / Path(file.name).name
            file.download(root=str(out_dir), replace=True)
            saved.append(dest)
    return saved


def plot_comparison(baseline_run, cm_run, out_path: Path):
    baseline_hist = get_history(baseline_run, [m[0] for m in METRICS])
    cm_hist       = get_history(cm_run,       [m[0] for m in METRICS])

    n = len(METRICS)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    fig.suptitle(
        f"CM Comparison\nBaseline: {baseline_run.name}\nCM: {cm_run.name}",
        fontsize=10, y=1.02
    )

    for ax, (key, label, note, lower_is_better) in zip(axes, METRICS):
        b_vals = baseline_hist.get(key, [])
        c_vals = cm_hist.get(key, [])

        if not b_vals and not c_vals:
            ax.set_visible(False)
            continue

        # Box + scatter
        data, labels, colors = [], [], []
        if b_vals:
            data.append(b_vals);   labels.append("baseline"); colors.append("#4C72B0")
        if c_vals:
            data.append(c_vals);   labels.append(f"cm={cm_run.config.get('cm_weight','?')}"); colors.append("#DD8452")

        bp = ax.boxplot(data, patch_artist=True, widths=0.5)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Annotate medians
        for i, vals in enumerate(data, 1):
            med = np.median(vals)
            ax.text(i, med, f"{med:.3f}", ha='center', va='bottom', fontsize=8)

        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"{label}\n({note})", fontsize=8)
        ax.grid(axis='y', alpha=0.3)

        # Shade better direction
        if lower_is_better and b_vals and c_vals:
            if np.median(c_vals) < np.median(b_vals):
                ax.set_facecolor("#e8f5e9")  # green tint = CM wins
        elif not lower_is_better and b_vals and c_vals:
            if np.median(c_vals) > np.median(b_vals):
                ax.set_facecolor("#e8f5e9")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"  Saved chart: {out_path}")
    plt.close()


def build_summary_dict(baseline_run, cm_run):
    """Build a dict of per-metric stats for JSON/CSV saving."""
    b_hist = get_history(baseline_run, [m[0] for m in METRICS])
    c_hist = get_history(cm_run,       [m[0] for m in METRICS])

    def tail_med(vals, frac=0.25):
        tail = vals[max(0, int(len(vals) * (1 - frac))):]
        return float(np.median(tail)) if tail else None

    record = {
        "subject":          cm_run.config.get("subject", "unknown"),
        "baseline_run":     baseline_run.name,
        "cm_run":           cm_run.name,
        "cm_weight":        cm_run.config.get("cm_weight", None),
        "frame_start":      cm_run.config.get("frame_start", None),
        "frame_end":        cm_run.config.get("frame_end", None),
        "metrics": {},
    }

    for key, label, note, lower_is_better in METRICS:
        b = b_hist.get(key, [])
        c = c_hist.get(key, [])
        b_med = tail_med(b)
        c_med = tail_med(c)
        delta_pct = None
        better = None
        if b_med is not None and c_med is not None and b_med != 0:
            delta_pct = (c_med - b_med) / abs(b_med) * 100
            better = (delta_pct < 0) if lower_is_better else (delta_pct > 0)
        record["metrics"][key] = {
            "baseline_median": b_med,
            "cm_median":       c_med,
            "delta_pct":       delta_pct,
            "better":          better,
            "lower_is_better": lower_is_better,
        }
    return record


def save_results_json(record, out_path: Path):
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"  Saved results: {out_path}")


def print_summary(baseline_run, cm_run):
    print("\n=== Summary ===")
    record = build_summary_dict(baseline_run, cm_run)
    print(f"  Baseline : {record['baseline_run']}")
    print(f"  CM run   : {record['cm_run']}  (weight={record['cm_weight']})")
    print()

    for key, label, note, lower_is_better in METRICS:
        m = record["metrics"].get(key, {})
        b_med = m.get("baseline_median")
        c_med = m.get("cm_median")
        if b_med is None and c_med is None:
            continue
        delta_pct = m.get("delta_pct")
        better    = m.get("better")
        if b_med is not None and c_med is not None:
            flag = "✓" if better else "✗"
            print(f"  {flag} {label:<35}  baseline={b_med:.4f}  cm={c_med:.4f}  ({delta_pct:+.1f}%)")
        elif c_med is not None:
            print(f"    {label:<35}  cm={c_med:.4f}  (n/a baseline)")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=str, default=None, help="Baseline run name or ID")
    parser.add_argument("--cm",       type=str, default=None, help="CM run name or ID")
    parser.add_argument("--subject",  type=str, default=None, help="Subject name for auto-detect filtering")
    parser.add_argument("--out-dir",  type=str, default=".", help="Where to save output chart and JSON")
    parser.add_argument("--project",  type=str, default=None)
    parser.add_argument("--entity",   type=str, default=None)
    args = parser.parse_args()

    project = args.project or WANDB_PROJECT
    entity  = args.entity  or WANDB_ENTITY

    api = wandb.Api()
    print(f"Fetching runs from {entity or 'default'}/{project}...")
    baseline_run, cm_run = fetch_runs(api, project, entity, args.baseline, args.cm,
                                      subject=args.subject)
    print(f"  Baseline : {baseline_run.name}")
    print(f"  CM run   : {cm_run.name}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nPlotting metric comparison...")
    plot_comparison(baseline_run, cm_run, out_dir / "cm_comparison.png")

    print("\nDownloading IWE images from CM run...")
    iwe_files = download_iwe_images(cm_run, out_dir / "iwe_images")
    if iwe_files:
        print(f"  Downloaded {len(iwe_files)} IWE images → {out_dir}/iwe_images/")
    else:
        print("  No IWE images found yet (run may not have completed, or cm_weight=0)")

    record = print_summary(baseline_run, cm_run)

    # Save per-subject JSON
    json_path = out_dir / "results.json"
    save_results_json(record, json_path)

    print(f"\nDone. Outputs saved to: {out_dir}/")
    print(f"  cm_comparison.png  — box-plot chart")
    print(f"  results.json       — structured metrics for aggregation")


if __name__ == "__main__":
    main()
