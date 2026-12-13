#!/usr/bin/env python3
"""
FAIR 2D Landmark Benchmark.

Compares detected landmarks on interpolated/predicted frames against
landmarks detected on the original ground truth frames.

Methods:
- TimeLens: Detect landmarks on TimeLens RGB output vs original
- Linear: N/A (no RGB output, mesh-based method)
- EFT: N/A (no RGB output, mesh-based method)

This benchmark directly measures "how visually accurate are the interpolated frames?"
"""

import os
import sys
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from quantitative.metrics.landmark_reprojection import detect_mediapipe_landmarks


def get_keyframe_indices(num_frames: int, stride: int):
    keyframes = list(range(0, num_frames, stride))
    if keyframes[-1] != num_frames - 1:
        keyframes.append(num_frames - 1)
    return keyframes


def get_intermediate_indices(keyframes):
    all_frames = set(range(keyframes[0], keyframes[-1] + 1))
    return sorted(all_frames - set(keyframes))


def run_timelens_landmark_benchmark(
    data_dir: Path,
    strides: list,
) -> pd.DataFrame:
    """
    Compare landmarks on TimeLens interpolated images vs original frames.
    """
    imgs_dir = data_dir / 'imgs'
    img_files = sorted(imgs_dir.glob('frame_*.png'))
    num_frames = len(img_files)

    print(f"Subject: {data_dir.name}")
    print(f"Frames: {num_frames}")
    print(f"Strides: {strides}\n")

    all_results = []

    for stride in strides:
        print(f"{'='*60}")
        print(f"Stride {stride}")
        print(f"{'='*60}")

        timelens_dir = data_dir / 'benchmark_results' / f'stride_{stride}' / 'timelens' / 'raw_output'

        if not timelens_dir.exists():
            print(f"  No TimeLens output at {timelens_dir}")
            continue

        keyframes = get_keyframe_indices(num_frames, stride)
        intermediates = get_intermediate_indices(keyframes)

        tl_files = sorted(timelens_dir.glob('*.png'))
        print(f"  TimeLens outputs: {len(tl_files)}")
        print(f"  Intermediate frames: {len(intermediates)}")

        # TimeLens outputs only intermediate frames
        # Map: tl_files[i] corresponds to intermediates[i]
        n_compare = min(len(tl_files), len(intermediates))

        for i in tqdm(range(n_compare), desc=f"  Stride {stride}"):
            frame_idx = intermediates[i]
            tl_path = tl_files[i]

            # Original frame
            orig_path = imgs_dir / f'frame_{frame_idx+1:05d}.png'
            if not orig_path.exists():
                continue

            # Load images
            orig_img = cv2.imread(str(orig_path))
            tl_img = cv2.imread(str(tl_path))

            if orig_img is None or tl_img is None:
                continue

            orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
            tl_rgb = cv2.cvtColor(tl_img, cv2.COLOR_BGR2RGB)

            # Detect landmarks
            orig_lmks = detect_mediapipe_landmarks(orig_rgb)
            tl_lmks = detect_mediapipe_landmarks(tl_rgb)

            if orig_lmks is None or tl_lmks is None:
                continue

            # Compute error
            diff = np.linalg.norm(orig_lmks - tl_lmks, axis=1)
            iod = np.linalg.norm(orig_lmks[36] - orig_lmks[45])
            if iod < 1.0:
                iod = 1.0

            all_results.append({
                'frame_idx': frame_idx,
                'stride': stride,
                'method': 'timelens',
                'nme': diff.mean() / iod,
                'mae_px': diff.mean(),
                'rmse_px': np.sqrt(np.mean(diff ** 2)),
                'max_px': diff.max(),
            })

        # Print stride summary
        stride_results = [r for r in all_results if r['stride'] == stride]
        if stride_results:
            nme_mean = np.mean([r['nme'] for r in stride_results])
            mae_mean = np.mean([r['mae_px'] for r in stride_results])
            print(f"  Results: NME={nme_mean:.4f}, MAE={mae_mean:.2f}px ({len(stride_results)} frames)")

    return pd.DataFrame(all_results)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fair 2D Landmark Benchmark")
    parser.add_argument("--data-dir", "-d", type=str, required=True)
    parser.add_argument("--strides", type=int, nargs='+', default=[2, 3, 4, 8, 16])
    parser.add_argument("--subjects", type=str, nargs='+', default=None,
                        help="Run on multiple subjects")
    args = parser.parse_args()

    if args.subjects:
        # Run on multiple subjects
        data_root = Path(args.data_dir).parent
        all_dfs = []
        for subject in args.subjects:
            data_dir = data_root / subject
            if data_dir.exists():
                df = run_timelens_landmark_benchmark(data_dir, args.strides)
                df['subject'] = subject
                all_dfs.append(df)

        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            output_dir = data_root / 'benchmark_combined'
            output_dir.mkdir(exist_ok=True)
            combined.to_csv(output_dir / 'timelens_2d_landmarks.csv', index=False)

            # Summary
            print("\n" + "="*70)
            print("COMBINED SUMMARY: TimeLens 2D Landmark Error")
            print("="*70)
            summary = combined.groupby(['stride', 'subject']).agg({
                'nme': 'mean',
                'mae_px': 'mean',
            }).round(4)
            print(summary)
    else:
        data_dir = Path(args.data_dir)
        df = run_timelens_landmark_benchmark(data_dir, args.strides)

        # Save
        output_dir = data_dir / 'benchmark_results' / 'landmark_2d'
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / 'timelens_fair_2d.csv', index=False)

        # Summary
        print("\n" + "="*70)
        print("SUMMARY: TimeLens 2D Landmark Error (Fair Benchmark)")
        print("="*70)

        for stride in sorted(df['stride'].unique()):
            subset = df[df['stride'] == stride]
            print(f"\nStride {stride}:")
            print(f"  NME:  {subset['nme'].mean():.4f} ± {subset['nme'].std():.4f}")
            print(f"  MAE:  {subset['mae_px'].mean():.2f} ± {subset['mae_px'].std():.2f} px")
            print(f"  RMSE: {subset['rmse_px'].mean():.2f} ± {subset['rmse_px'].std():.2f} px")

        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        means = df.groupby('stride')['nme'].mean()
        stds = df.groupby('stride')['nme'].std()
        ax.errorbar(means.index, means.values, yerr=stds.values,
                    marker='o', linewidth=2, capsize=5, label='TimeLens')
        ax.set_xlabel('Keyframe Stride')
        ax.set_ylabel('NME (Normalized Mean Error)')
        ax.set_title('TimeLens 2D Landmark Error vs Stride\n(lower is better)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'timelens_nme_vs_stride.png', dpi=150)
        print(f"\nPlot saved to {output_dir / 'timelens_nme_vs_stride.png'}")
        print(f"Results saved to {output_dir / 'timelens_fair_2d.csv'}")


if __name__ == "__main__":
    main()
