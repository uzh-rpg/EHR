#!/usr/bin/env python3
"""
CLI evaluation script for comparing EFT against baselines.

Usage:
    python -m quantitative.evaluate \
        --eft-dir /home/samuel/data/FINAL/4/output/flame_fitting \
        --baseline-dir /home/samuel/data/FINAL/4/Baselines/DECA_Baseline/params \
        --output results.csv
"""

import argparse
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from quantitative.compare import MeshComparator, summarize_comparison, print_summary


def main():
    parser = argparse.ArgumentParser(
        description="Compare EFT mesh results against baselines",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Compare EFT vs DECA baseline
    python -m quantitative.evaluate \\
        --eft-dir /home/samuel/data/FINAL/4/output/flame_fitting \\
        --baseline-dir /home/samuel/data/FINAL/4/Baselines/DECA_Baseline/params

    # Compare with custom patterns
    python -m quantitative.evaluate \\
        --eft-dir /path/to/eft \\
        --baseline-dir /path/to/baseline \\
        --eft-pattern "frame_*_fit_000.npz" \\
        --baseline-pattern "frame_*.npz"

    # Skip mesh computation (faster, parameter metrics only)
    python -m quantitative.evaluate \\
        --eft-dir /path/to/eft \\
        --baseline-dir /path/to/baseline \\
        --no-mesh
        """
    )

    parser.add_argument(
        "--eft-dir",
        type=str,
        required=True,
        help="Directory containing EFT flame fitting results (NPZ files)"
    )
    parser.add_argument(
        "--baseline-dir",
        type=str,
        required=True,
        help="Directory containing baseline results (NPZ files)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output CSV file path. If not specified, prints to stdout."
    )
    parser.add_argument(
        "--eft-pattern",
        type=str,
        default="frame_*_fit_*.npz",
        help="Glob pattern for EFT files (default: frame_*_fit_*.npz)"
    )
    parser.add_argument(
        "--baseline-pattern",
        type=str,
        default=None,
        help="Glob pattern for baseline files (default: same as eft-pattern)"
    )
    parser.add_argument(
        "--no-mesh",
        action="store_true",
        help="Skip mesh-based metrics (faster, parameter metrics only)"
    )
    parser.add_argument(
        "--no-params",
        action="store_true",
        help="Skip parameter-space metrics"
    )
    parser.add_argument(
        "--allow-scale",
        action="store_true",
        default=True,
        help="Allow scale in Procrustes alignment (default: True)"
    )
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable scale in Procrustes alignment (rigid only)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device for FLAME model (default: cuda:0)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )

    args = parser.parse_args()

    # Validate directories
    if not os.path.isdir(args.eft_dir):
        print(f"Error: EFT directory not found: {args.eft_dir}")
        sys.exit(1)
    if not os.path.isdir(args.baseline_dir):
        print(f"Error: Baseline directory not found: {args.baseline_dir}")
        sys.exit(1)

    # Handle scale argument
    allow_scale = not args.no_scale

    # Initialize comparator
    if not args.quiet:
        print(f"Initializing FLAME model on {args.device}...")

    comparator = MeshComparator(
        device=args.device,
        allow_scale=allow_scale,
    )

    # Run comparison
    if not args.quiet:
        print(f"\nComparing:")
        print(f"  EFT:      {args.eft_dir}")
        print(f"  Baseline: {args.baseline_dir}")
        print()

    df = comparator.compare_sequences(
        dir_a=args.eft_dir,
        dir_b=args.baseline_dir,
        pattern_a=args.eft_pattern,
        pattern_b=args.baseline_pattern,
        compute_mesh=not args.no_mesh,
        compute_params=not args.no_params,
        verbose=not args.quiet,
    )

    if len(df) == 0:
        print("Error: No common frames found between directories.")
        sys.exit(1)

    # Compute summary
    summary = summarize_comparison(df)

    # Print summary
    if not args.quiet:
        print_summary(summary)

    # Save results
    if args.output:
        df.to_csv(args.output, index=False)
        if not args.quiet:
            print(f"\nResults saved to: {args.output}")

        # Also save summary
        summary_path = args.output.replace('.csv', '_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("COMPARISON SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            for metric, stats in summary.items():
                f.write(f"{metric}:\n")
                for stat_name, stat_val in stats.items():
                    f.write(f"  {stat_name}: {stat_val:.6f}\n")
                f.write("\n")
        if not args.quiet:
            print(f"Summary saved to: {summary_path}")
    else:
        # Print full results to stdout
        print("\nFull Results:")
        print(df.to_string())

    return df, summary


if __name__ == "__main__":
    main()
