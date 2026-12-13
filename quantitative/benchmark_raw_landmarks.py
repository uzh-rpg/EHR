#!/usr/bin/env python3
"""
Raw Spline vs Linear Landmark Comparison (bypasses FLAME fitting).

Compares event-tracked spline landmarks and linearly-interpolated landmarks
directly against MediaPipe ground truth on original images.

This isolates the tracking quality from FLAME fitting quality.

Usage:
    python benchmark_raw_landmarks.py --data-dir /home/samuel/data/FINAL/4
    python benchmark_raw_landmarks.py --data-dir /home/samuel/data/FINAL/4 --strides 8 16
"""

import argparse
import pickle
import sys
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from quantitative.metrics.landmark_reprojection import detect_mediapipe_landmarks

# MediaPipe 478 -> 68-point mapping (same as in landmark_reprojection.py)
MP_TO_68 = [
    # Jaw (0-16): 17 points
    162, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365,
    # Right eyebrow (17-21): 5 points
    70, 63, 105, 66, 107,
    # Left eyebrow (22-26): 5 points
    336, 296, 334, 293, 300,
    # Nose (27-35): 9 points
    168, 6, 197, 195, 5, 4, 1, 19, 94,
    # Right eye (36-41): 6 points
    33, 160, 158, 133, 153, 144,
    # Left eye (42-47): 6 points
    362, 385, 387, 263, 373, 380,
    # Outer lip (48-59): 12 points
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
    # Inner lip (60-67): 8 points
    78, 82, 13, 312, 308, 317, 14, 87,
]

# 68-point landmark regions
REGIONS = {
    'mouth': list(range(48, 68)),   # 20 points
    'eyes': list(range(36, 48)),    # 12 points
    'nose': list(range(27, 36)),    # 9 points
    'jaw': list(range(0, 17)),      # 17 points
    'brows': list(range(17, 27)),   # 10 points
}


def get_keyframe_indices(num_frames, stride):
    keyframes = list(range(0, num_frames, stride))
    if keyframes[-1] != num_frames - 1:
        keyframes.append(num_frames - 1)
    return keyframes


def spline_478_to_68(spline_lmks_478):
    """Convert 478-point spline landmarks to 68-point."""
    return spline_lmks_478[MP_TO_68]  # (68, 2)


def compute_nme_and_regions(pred_68, gt_68):
    """Compute NME (normalized by inter-ocular distance) overall and per-region."""
    iod = np.linalg.norm(gt_68[36] - gt_68[45])
    if iod < 1.0:
        iod = 1.0

    diff = np.linalg.norm(pred_68 - gt_68, axis=1)  # (68,)

    result = {
        'nme': diff.mean() / iod,
        'mae_px': diff.mean(),
    }

    for region_name, indices in REGIONS.items():
        region_diff = diff[indices]
        result[f'nme_{region_name}'] = region_diff.mean() / iod
        result[f'mae_{region_name}_px'] = region_diff.mean()

    return result


def run_benchmark(data_dir: Path, strides: list):
    """Compare raw spline vs linear landmarks against MediaPipe ground truth."""

    imgs_dir = data_dir / 'imgs'
    spline_path = data_dir / 'output' / 'splines' / 'spline_cache.pkl'
    subject = data_dir.name

    img_files = sorted(imgs_dir.glob('frame_*.png'))
    num_imgs = len(img_files)

    print(f"Subject: {subject}")
    print(f"Image files: {num_imgs}")

    # Load spline cache
    with open(spline_path, 'rb') as f:
        cache = pickle.load(f)
    spline_lmks = cache['smoothed_lmks']  # (T, 478, 2) in original image coords
    num_spline_frames = spline_lmks.shape[0]
    print(f"Spline frames: {num_spline_frames}")

    # Use min of image count and spline count to avoid OOB
    num_frames = min(num_imgs, num_spline_frames)
    print(f"Using {num_frames} frames (min of images and spline data)")

    all_results = []

    for stride in strides:
        print(f"\n{'='*60}")
        print(f"Stride {stride}")
        print(f"{'='*60}")

        keyframes = get_keyframe_indices(num_frames, stride)
        # Clamp last keyframe to valid spline range
        keyframes = [min(kf, num_spline_frames - 1) for kf in keyframes]
        keyframes = sorted(set(keyframes))  # deduplicate

        # Get intermediate frame indices (between keyframes, not keyframes themselves)
        all_frame_set = set()
        for i in range(len(keyframes) - 1):
            for f in range(keyframes[i] + 1, keyframes[i + 1]):
                all_frame_set.add(f)
        intermediates = sorted(all_frame_set)

        if not intermediates:
            print(f"  No intermediates for stride {stride}")
            continue

        print(f"  Keyframes: {len(keyframes)}, Intermediates: {len(intermediates)}")

        for frame_idx in tqdm(intermediates, desc=f"  Stride {stride}"):
            # Clamp frame_idx to valid spline range
            if frame_idx >= num_spline_frames:
                continue

            # Load original image and detect MediaPipe landmarks (ground truth)
            img_path = imgs_dir / f'frame_{frame_idx + 1:05d}.png'
            if not img_path.exists():
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            gt_478 = None

            # Use MediaPipe for ground truth
            gt_68 = detect_mediapipe_landmarks(img_rgb)
            if gt_68 is None:
                continue

            # --- Spline landmarks ---
            spline_68 = spline_478_to_68(spline_lmks[frame_idx])  # (68, 2)

            # --- Linear interpolation landmarks ---
            # Find flanking keyframes
            kf_before = None
            kf_after = None
            for i in range(len(keyframes) - 1):
                if keyframes[i] <= frame_idx < keyframes[i + 1]:
                    kf_before = keyframes[i]
                    kf_after = keyframes[i + 1]
                    break

            if kf_before is None or kf_after is None:
                continue

            alpha = (frame_idx - kf_before) / (kf_after - kf_before)
            linear_478 = (1 - alpha) * spline_lmks[kf_before] + alpha * spline_lmks[kf_after]
            linear_68 = linear_478[MP_TO_68]  # (68, 2)

            # Compute metrics for spline
            spline_metrics = compute_nme_and_regions(spline_68, gt_68)
            spline_metrics['frame_idx'] = frame_idx
            spline_metrics['stride'] = stride
            spline_metrics['method'] = 'spline'
            spline_metrics['alpha'] = alpha
            all_results.append(spline_metrics)

            # Compute metrics for linear
            linear_metrics = compute_nme_and_regions(linear_68, gt_68)
            linear_metrics['frame_idx'] = frame_idx
            linear_metrics['stride'] = stride
            linear_metrics['method'] = 'linear'
            linear_metrics['alpha'] = alpha
            all_results.append(linear_metrics)

        # Print stride summary
        spline_results = [r for r in all_results if r['stride'] == stride and r['method'] == 'spline']
        linear_results = [r for r in all_results if r['stride'] == stride and r['method'] == 'linear']

        if spline_results and linear_results:
            s_nme = np.mean([r['nme'] for r in spline_results])
            l_nme = np.mean([r['nme'] for r in linear_results])
            s_mouth = np.mean([r['nme_mouth'] for r in spline_results])
            l_mouth = np.mean([r['nme_mouth'] for r in linear_results])
            s_eyes = np.mean([r['nme_eyes'] for r in spline_results])
            l_eyes = np.mean([r['nme_eyes'] for r in linear_results])

            winner = "SPLINE" if s_nme < l_nme else "LINEAR"
            print(f"\n  Overall NME:  Spline={s_nme:.4f}  Linear={l_nme:.4f}  ({winner} wins)")
            mouth_winner = "SPLINE" if s_mouth < l_mouth else "LINEAR"
            print(f"  Mouth NME:    Spline={s_mouth:.4f}  Linear={l_mouth:.4f}  ({mouth_winner} wins)")
            eye_winner = "SPLINE" if s_eyes < l_eyes else "LINEAR"
            print(f"  Eyes NME:     Spline={s_eyes:.4f}  Linear={l_eyes:.4f}  ({eye_winner} wins)")

    return pd.DataFrame(all_results)


def main():
    parser = argparse.ArgumentParser(
        description="Compare raw spline vs linear landmarks against MediaPipe ground truth")
    parser.add_argument("--data-dir", "-d", type=str, required=True)
    parser.add_argument("--strides", type=int, nargs='+', default=[2, 4, 8, 16])
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    df = run_benchmark(data_dir, args.strides)

    if len(df) == 0:
        print("No results!")
        return

    # Save
    output_dir = data_dir / 'benchmark_results' / 'landmark_2d'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'raw_spline_vs_linear.csv'
    df.to_csv(output_path, index=False)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: Raw Spline vs Linear (Direct Landmark Comparison)")
    print("=" * 70)

    for stride in sorted(df['stride'].unique()):
        print(f"\nStride {stride}:")
        for method in ['spline', 'linear']:
            subset = df[(df['stride'] == stride) & (df['method'] == method)]
            if len(subset) == 0:
                continue
            print(f"  {method.upper():8s}: NME={subset['nme'].mean():.4f} ± {subset['nme'].std():.4f}"
                  f"  |  Mouth={subset['nme_mouth'].mean():.4f}"
                  f"  |  Eyes={subset['nme_eyes'].mean():.4f}"
                  f"  ({len(subset)} frames)")

    # Spline win rate per stride
    print(f"\n{'='*70}")
    print("SPLINE WIN RATE (per frame, spline NME < linear NME)")
    print(f"{'='*70}")
    for stride in sorted(df['stride'].unique()):
        spline = df[(df['stride'] == stride) & (df['method'] == 'spline')].set_index('frame_idx')
        linear = df[(df['stride'] == stride) & (df['method'] == 'linear')].set_index('frame_idx')
        common = spline.index.intersection(linear.index)
        if len(common) == 0:
            continue
        wins = (spline.loc[common, 'nme'].values < linear.loc[common, 'nme'].values).sum()
        mouth_wins = (spline.loc[common, 'nme_mouth'].values < linear.loc[common, 'nme_mouth'].values).sum()
        print(f"  Stride {stride:2d}: Overall {wins}/{len(common)} ({100*wins/len(common):.1f}%)"
              f"  |  Mouth {mouth_wins}/{len(common)} ({100*mouth_wins/len(common):.1f}%)")

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
