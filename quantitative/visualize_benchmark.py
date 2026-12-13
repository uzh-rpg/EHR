#!/usr/bin/env python3
"""
Visualize benchmark results: EFT vs TimeLens vs Linear Interpolation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_ROOT = Path("/home/samuel/data/FINAL")
SUBJECTS = ["4", "Alessandro", "Me", "Blink", "Mouth"]
STRIDES = [2, 3, 4, 5, 6, 8, 12, 16]
METHODS = ["eft", "timelens", "linear"]
METHOD_LABELS = {"eft": "EFT (Events)", "timelens": "TimeLens", "linear": "Linear Interp"}
METHOD_COLORS = {"eft": "#2ecc71", "timelens": "#3498db", "linear": "#e74c3c"}

def load_all_results():
    """Load all benchmark results into a single DataFrame."""
    all_data = []

    for subject in SUBJECTS:
        for stride in STRIDES:
            csv_path = DATA_ROOT / subject / "benchmark_results" / f"stride_{stride}" / "comparison.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                df['subject'] = subject
                df['stride'] = stride
                all_data.append(df)

    if not all_data:
        print("No data found!")
        return None

    return pd.concat(all_data, ignore_index=True)


def compute_summary_stats(df):
    """Compute mean metrics per subject/stride/method."""
    summary = []

    for subject in SUBJECTS:
        for stride in STRIDES:
            subset = df[(df['subject'] == subject) & (df['stride'] == stride)]
            if len(subset) == 0:
                continue

            row = {'subject': subject, 'stride': stride, 'n_frames': len(subset)}

            for method in METHODS:
                for metric in ['vertex_rmse', 'exp_l2', 'jaw_l2']:
                    col = f'{method}_{metric}'
                    if col in subset.columns:
                        values = subset[col].dropna()
                        if len(values) > 0:
                            row[f'{method}_{metric}_mean'] = values.mean()
                            row[f'{method}_{metric}_std'] = values.std()
                        else:
                            row[f'{method}_{metric}_mean'] = np.nan
                            row[f'{method}_{metric}_std'] = np.nan

            summary.append(row)

    return pd.DataFrame(summary)


def plot_metric_vs_stride(summary_df, metric='vertex_rmse', output_path=None):
    """Plot metric vs stride for all methods, aggregated across subjects."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Aggregate across subjects
    agg = summary_df.groupby('stride').agg({
        f'{m}_{metric}_mean': ['mean', 'std'] for m in METHODS
    }).reset_index()

    for method in METHODS:
        col_mean = (f'{method}_{metric}_mean', 'mean')
        col_std = (f'{method}_{metric}_mean', 'std')

        if col_mean in agg.columns:
            y = agg[col_mean].values
            yerr = agg[col_std].values

            ax.errorbar(
                agg['stride'], y, yerr=yerr,
                label=METHOD_LABELS[method],
                color=METHOD_COLORS[method],
                marker='o', linewidth=2, markersize=8,
                capsize=4
            )

    ax.set_xlabel('Keyframe Stride (frames skipped + 1)', fontsize=12)
    ax.set_ylabel(f'{metric} (mean ± std across subjects)', fontsize=12)
    ax.set_title(f'{metric.replace("_", " ").title()} vs Temporal Stride', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(STRIDES)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Saved: {output_path}")
    return fig, ax


def plot_per_subject(summary_df, metric='vertex_rmse', output_path=None):
    """Plot metric vs stride for each subject separately."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()

    for idx, subject in enumerate(SUBJECTS):
        ax = axes[idx]
        subset = summary_df[summary_df['subject'] == subject]

        for method in METHODS:
            col = f'{method}_{metric}_mean'
            if col in subset.columns:
                y = subset[col].values
                ax.plot(
                    subset['stride'], y,
                    label=METHOD_LABELS[method],
                    color=METHOD_COLORS[method],
                    marker='o', linewidth=2, markersize=6
                )

        ax.set_title(f'{subject}', fontsize=12)
        ax.set_xlabel('Stride')
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(STRIDES)
        if idx == 0:
            ax.legend(fontsize=9)

    # Hide empty subplot
    axes[-1].axis('off')

    fig.suptitle(f'{metric.replace("_", " ").title()} by Subject', fontsize=14)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Saved: {output_path}")
    return fig, axes


def plot_method_comparison_bars(summary_df, stride=8, output_path=None):
    """Bar chart comparing methods at a specific stride."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    metrics = ['vertex_rmse', 'exp_l2', 'jaw_l2']
    metric_labels = ['Vertex RMSE (m)', 'Expression L2', 'Jaw L2']

    subset = summary_df[summary_df['stride'] == stride]

    for ax, metric, label in zip(axes, metrics, metric_labels):
        x = np.arange(len(SUBJECTS))
        width = 0.25

        for i, method in enumerate(METHODS):
            col = f'{method}_{metric}_mean'
            if col in subset.columns:
                values = []
                for subject in SUBJECTS:
                    row = subset[subset['subject'] == subject]
                    if len(row) > 0 and not pd.isna(row[col].values[0]):
                        values.append(row[col].values[0])
                    else:
                        values.append(0)

                ax.bar(x + i*width, values, width,
                       label=METHOD_LABELS[method], color=METHOD_COLORS[method])

        ax.set_ylabel(label)
        ax.set_xticks(x + width)
        ax.set_xticklabels(SUBJECTS, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(f'Method Comparison at Stride={stride}', fontsize=14)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Saved: {output_path}")
    return fig, axes


def plot_relative_improvement(summary_df, output_path=None):
    """Plot EFT and TimeLens improvement over Linear baseline."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Aggregate across subjects
    agg = summary_df.groupby('stride').agg({
        f'{m}_vertex_rmse_mean': 'mean' for m in METHODS
    }).reset_index()

    # Compute relative performance (ratio to linear)
    for method in ['eft', 'timelens']:
        col = f'{method}_vertex_rmse_mean'
        linear_col = 'linear_vertex_rmse_mean'
        if col in agg.columns and linear_col in agg.columns:
            ratio = agg[col] / agg[linear_col]
            ax.plot(
                agg['stride'], ratio,
                label=f'{METHOD_LABELS[method]} / Linear',
                color=METHOD_COLORS[method],
                marker='o', linewidth=2, markersize=8
            )

    ax.axhline(y=1.0, color='gray', linestyle='--', label='Linear baseline')
    ax.set_xlabel('Keyframe Stride', fontsize=12)
    ax.set_ylabel('Ratio to Linear Interpolation (lower = better)', fontsize=12)
    ax.set_title('Relative Performance vs Linear Baseline (vertex_rmse)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(STRIDES)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Saved: {output_path}")
    return fig, ax


def print_summary_table(summary_df):
    """Print summary statistics."""
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY: Mean vertex_rmse (mm) across all subjects")
    print("="*80)

    # Aggregate across subjects
    agg = summary_df.groupby('stride').agg({
        f'{m}_vertex_rmse_mean': 'mean' for m in METHODS
    }).reset_index()

    print(f"\n{'Stride':>8} | {'EFT':>12} | {'TimeLens':>12} | {'Linear':>12} | {'Winner':>12}")
    print("-"*65)

    for _, row in agg.iterrows():
        stride = int(row['stride'])
        eft = row['eft_vertex_rmse_mean'] * 1000  # Convert to mm
        tl = row['timelens_vertex_rmse_mean'] * 1000 if not pd.isna(row['timelens_vertex_rmse_mean']) else float('nan')
        lin = row['linear_vertex_rmse_mean'] * 1000

        values = {'EFT': eft, 'TimeLens': tl, 'Linear': lin}
        winner = min((v, k) for k, v in values.items() if not pd.isna(v))[1]

        print(f"{stride:>8} | {eft:>10.3f}mm | {tl:>10.3f}mm | {lin:>10.3f}mm | {winner:>12}")

    print("\n" + "="*80)
    print("WHY IS LINEAR OFTEN WINNING?")
    print("="*80)
    print("""
1. GROUND TRUTH BIAS: The ground truth is DECA baseline (per-frame DECA fits).
   Linear interpolation uses DECA fits at keyframes, so it naturally matches
   the DECA ground truth well - they share the same model/initialization.

2. SMOOTH MOTION: For slow/smooth motion, linear interpolation between nearby
   DECA fits approximates intermediate frames well.

3. EFT USES DIFFERENT MODEL: EFT optimizes FLAME parameters with event-guided
   landmarks, which may produce geometrically correct but DECA-dissimilar results.

4. COORDINATE SPACE: There may be subtle coordinate/scale differences between
   EFT's output and DECA baseline.

WHAT THIS MEANS:
- Linear "winning" doesn't mean it's more accurate - it means it's more similar to DECA
- For a fair evaluation, we'd need ground truth 3D scans or high-FPS captures
- At high strides (8, 12, 16), if EFT/TimeLens don't improve vs linear,
  they're not capturing inter-frame motion well
""")


def main():
    output_dir = DATA_ROOT / "benchmark_charts"
    output_dir.mkdir(exist_ok=True)

    print("Loading benchmark results...")
    df = load_all_results()
    if df is None:
        return

    print(f"Loaded {len(df)} frame comparisons")

    print("Computing summary statistics...")
    summary = compute_summary_stats(df)

    # Print text summary
    print_summary_table(summary)

    # Generate plots
    print("\nGenerating plots...")

    plot_metric_vs_stride(summary, 'vertex_rmse',
                          output_dir / 'vertex_rmse_vs_stride.png')

    plot_metric_vs_stride(summary, 'exp_l2',
                          output_dir / 'exp_l2_vs_stride.png')

    plot_per_subject(summary, 'vertex_rmse',
                     output_dir / 'vertex_rmse_per_subject.png')

    plot_method_comparison_bars(summary, 8,
                                output_dir / 'comparison_stride8.png')

    plot_relative_improvement(summary,
                              output_dir / 'relative_to_linear.png')

    print(f"\nAll charts saved to: {output_dir}")

    # Save summary CSV
    summary.to_csv(output_dir / 'summary_stats.csv', index=False)
    print(f"Summary stats saved to: {output_dir / 'summary_stats.csv'}")


if __name__ == "__main__":
    main()
