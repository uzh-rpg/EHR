#!/usr/bin/env python3
"""
Combine 2D landmark benchmark results across all subjects.
Creates a comprehensive comparison of EFT vs TimeLens.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_all_results(data_root: Path, subjects: list):
    """Load EFT and TimeLens results from all subjects."""
    eft_results = []
    timelens_results = []

    for subject in subjects:
        subject_dir = data_root / subject / 'benchmark_results' / 'landmark_2d'

        # EFT results
        eft_csv = subject_dir / 'eft_render_vs_aligned.csv'
        if eft_csv.exists():
            df = pd.read_csv(eft_csv)
            df['subject'] = subject
            eft_results.append(df)
            print(f"Loaded EFT: {subject} ({len(df)} frames)")

        # TimeLens results
        tl_csv = subject_dir / 'timelens_fair_2d.csv'
        if tl_csv.exists():
            df = pd.read_csv(tl_csv)
            df['subject'] = subject
            timelens_results.append(df)
            print(f"Loaded TimeLens: {subject} ({len(df)} frames)")

    eft_df = pd.concat(eft_results, ignore_index=True) if eft_results else pd.DataFrame()
    tl_df = pd.concat(timelens_results, ignore_index=True) if timelens_results else pd.DataFrame()

    return eft_df, tl_df


def create_comparison_plot(eft_df, tl_df, output_dir: Path):
    """Create comparison plots."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: NME vs Stride (aggregated across subjects)
    ax = axes[0]

    # EFT
    if len(eft_df) > 0:
        eft_summary = eft_df.groupby('stride')['nme'].agg(['mean', 'std'])
        ax.errorbar(eft_summary.index, eft_summary['mean'], yerr=eft_summary['std'],
                    marker='o', linewidth=2.5, capsize=5, label='EFT (Ours)', color='green',
                    markersize=8)

    # TimeLens
    if len(tl_df) > 0:
        tl_summary = tl_df.groupby('stride')['nme'].agg(['mean', 'std'])
        ax.errorbar(tl_summary.index, tl_summary['mean'], yerr=tl_summary['std'],
                    marker='s', linewidth=2.5, capsize=5, label='TimeLens', color='blue',
                    markersize=8)

    ax.set_xlabel('Keyframe Stride', fontsize=12)
    ax.set_ylabel('NME (Normalized Mean Error)', fontsize=12)
    ax.set_title('2D Landmark Error vs Stride\n(All Subjects Combined)', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks([2, 4, 8, 16])

    # Plot 2: Per-subject breakdown at stride 8
    ax = axes[1]

    stride = 8
    subjects = sorted(eft_df['subject'].unique())
    x = np.arange(len(subjects))
    width = 0.35

    # EFT per subject
    eft_means = []
    eft_stds = []
    for subj in subjects:
        subj_data = eft_df[(eft_df['subject'] == subj) & (eft_df['stride'] == stride)]
        eft_means.append(subj_data['nme'].mean() if len(subj_data) > 0 else 0)
        eft_stds.append(subj_data['nme'].std() if len(subj_data) > 0 else 0)

    # TimeLens per subject
    tl_means = []
    tl_stds = []
    for subj in subjects:
        subj_data = tl_df[(tl_df['subject'] == subj) & (tl_df['stride'] == stride)]
        tl_means.append(subj_data['nme'].mean() if len(subj_data) > 0 else 0)
        tl_stds.append(subj_data['nme'].std() if len(subj_data) > 0 else 0)

    bars1 = ax.bar(x - width/2, eft_means, width, yerr=eft_stds, label='EFT (Ours)',
                   color='green', alpha=0.8, capsize=3)
    bars2 = ax.bar(x + width/2, tl_means, width, yerr=tl_stds, label='TimeLens',
                   color='blue', alpha=0.8, capsize=3)

    ax.set_xlabel('Subject', fontsize=12)
    ax.set_ylabel('NME', fontsize=12)
    ax.set_title(f'2D Landmark Error by Subject (Stride {stride})', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(subjects)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_dir / 'combined_eft_vs_timelens_2d.png', dpi=150)
    print(f"\nPlot saved to {output_dir / 'combined_eft_vs_timelens_2d.png'}")


def print_summary_table(eft_df, tl_df):
    """Print summary statistics."""

    print("\n" + "="*80)
    print("COMBINED 2D LANDMARK BENCHMARK RESULTS")
    print("="*80)
    print("\nNote: Linear interpolation is excluded from 2D landmark comparison")
    print("because it only produces FLAME parameters, not RGB images.")
    print("Linear can be compared via mesh metrics (vertex_rmse, etc.).")

    print("\n### EFT (Ours) - Rendered vs Aligned Original ###")
    if len(eft_df) > 0:
        summary = eft_df.groupby('stride').agg({
            'nme': ['mean', 'std', 'count'],
            'mae_px': ['mean', 'std']
        }).round(4)
        print(summary)
        print(f"\nTotal EFT frames: {len(eft_df)}")

    print("\n### TimeLens - Interpolated vs Original ###")
    if len(tl_df) > 0:
        summary = tl_df.groupby('stride').agg({
            'nme': ['mean', 'std', 'count'],
            'mae_px': ['mean', 'std']
        }).round(4)
        print(summary)
        print(f"\nTotal TimeLens frames: {len(tl_df)}")

    # Direct comparison
    print("\n" + "="*80)
    print("DIRECT COMPARISON (lower NME is better)")
    print("="*80)

    strides = sorted(set(eft_df['stride'].unique()) & set(tl_df['stride'].unique()))

    print(f"\n{'Stride':<10}{'EFT NME':<15}{'TimeLens NME':<15}{'Winner':<15}{'Improvement':<15}")
    print("-"*70)

    for stride in strides:
        eft_nme = eft_df[eft_df['stride'] == stride]['nme'].mean()
        tl_nme = tl_df[tl_df['stride'] == stride]['nme'].mean()

        if eft_nme < tl_nme:
            winner = "EFT"
            improvement = f"{((tl_nme - eft_nme) / tl_nme * 100):.1f}% better"
        else:
            winner = "TimeLens"
            improvement = f"{((eft_nme - tl_nme) / eft_nme * 100):.1f}% better"

        print(f"{stride:<10}{eft_nme:.4f}{'':>7}{tl_nme:.4f}{'':>7}{winner:<15}{improvement:<15}")


def main():
    data_root = Path('/home/samuel/data/FINAL')
    subjects = ['4', 'Alessandro', 'Me', 'Blink', 'Mouth']

    output_dir = data_root / 'benchmark_combined'
    output_dir.mkdir(exist_ok=True)

    print("Loading results from all subjects...")
    eft_df, tl_df = load_all_results(data_root, subjects)

    # Save combined CSVs
    if len(eft_df) > 0:
        eft_df.to_csv(output_dir / 'eft_2d_all_subjects.csv', index=False)
    if len(tl_df) > 0:
        tl_df.to_csv(output_dir / 'timelens_2d_all_subjects.csv', index=False)

    # Print summary
    print_summary_table(eft_df, tl_df)

    # Create plot
    create_comparison_plot(eft_df, tl_df, output_dir)

    print(f"\nCombined results saved to {output_dir}")


if __name__ == "__main__":
    main()
