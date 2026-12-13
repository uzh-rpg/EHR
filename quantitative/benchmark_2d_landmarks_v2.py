#!/usr/bin/env python3
"""
Fair 2D landmark benchmark - comparing on RENDERED images.

For each method's output, we:
1. Detect landmarks on the rendered face image (stored in NPZ)
2. Compare to the FLAME projected landmarks

This removes the alignment/coordinate space issue since everything
is in the same 256x256 space.

Alternative: Also compare EFT spline landmarks to MediaPipe on original frames.
"""

import os
import sys
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch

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


def compute_landmark_error_from_render(npz_path: str) -> dict:
    """
    Compute landmark error by detecting on rendered image vs stored landmarks.

    This measures: "Does the rendered face look like it has the landmarks in the right place?"
    """
    data = np.load(npz_path, allow_pickle=True)

    # Get rendered image
    if 'mesh_rendered' in data.files:
        rendered = data['mesh_rendered']
    elif 'shape_rendered' in data.files:
        rendered = data['shape_rendered']
    else:
        return None

    if rendered.ndim == 4:
        rendered = rendered[0]

    # Convert to uint8 RGB
    rendered = np.clip(rendered, 0, 255).astype(np.uint8)
    if rendered.shape[-1] == 4:  # RGBA
        rendered = rendered[:, :, :3]

    # Detect landmarks on rendered
    detected = detect_mediapipe_landmarks(rendered)
    if detected is None:
        return None

    # Get stored landmarks
    if 'lmks_68' not in data.files:
        return None

    stored = data['lmks_68']
    if stored.ndim == 3:
        stored = stored[0]

    # Convert normalized to pixel coords
    h, w = rendered.shape[:2]
    if stored.max() <= 1.5:
        stored = stored * np.array([w, h])

    # Compute error
    diff = np.linalg.norm(detected - stored, axis=1)

    # NME with inter-ocular distance
    iod = np.linalg.norm(detected[36] - detected[45])
    if iod < 1e-6:
        iod = 1.0

    return {
        'nme': diff.mean() / iod,
        'rmse_px': np.sqrt(np.mean(diff ** 2)),
        'mae_px': diff.mean(),
    }


def compare_spline_to_mediapipe(
    data_dir: Path,
    stride: int,
    device: str = 'cuda:0'
) -> pd.DataFrame:
    """
    Compare EFT's spline-interpolated landmarks to MediaPipe detections.

    This measures: "How accurate are the event-interpolated landmarks?"
    """
    import pickle

    # Load spline cache
    spline_cache_path = data_dir / 'output' / 'splines' / 'spline_cache.pkl'
    if not spline_cache_path.exists():
        print(f"No spline cache at {spline_cache_path}")
        return None

    with open(spline_cache_path, 'rb') as f:
        spline_cache = pickle.load(f)

    imgs_dir = data_dir / 'imgs'
    img_files = sorted(imgs_dir.glob('frame_*.png'))
    num_frames = len(img_files)

    keyframes = get_keyframe_indices(num_frames, stride)
    intermediates = get_intermediate_indices(keyframes)

    results = []

    print(f"  Comparing spline landmarks to MediaPipe on {len(intermediates)} intermediate frames...")

    for frame_idx in tqdm(intermediates, desc="  Spline vs MP"):
        # Load original image
        img_path = imgs_dir / f'frame_{frame_idx+1:05d}.png'
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # Detect MediaPipe landmarks
        mp_lmks = detect_mediapipe_landmarks(img_rgb)
        if mp_lmks is None:
            continue

        # Get spline landmarks for this frame
        # Spline cache format: {landmark_idx: {'spline': scipy spline, 'times': [...], ...}}
        # We need to evaluate splines at the frame timestamp

        # The splines are typically fit on normalized time [0, 1] over the sequence
        t_normalized = frame_idx / (num_frames - 1)

        # Try to get spline landmarks
        try:
            spline_lmks = np.zeros((68, 2))
            for lmk_idx in range(68):
                if lmk_idx in spline_cache:
                    spline_data = spline_cache[lmk_idx]
                    if 'spline' in spline_data and spline_data['spline'] is not None:
                        # Evaluate spline
                        xy = spline_data['spline'](t_normalized)
                        spline_lmks[lmk_idx] = xy
                    elif 'positions' in spline_data:
                        # Interpolate from positions array
                        positions = spline_data['positions']
                        times = spline_data.get('times', np.linspace(0, 1, len(positions)))
                        # Linear interpolation
                        spline_lmks[lmk_idx] = np.interp(
                            t_normalized,
                            times,
                            positions
                        )
        except Exception as e:
            continue

        # Spline landmarks are typically in original image coordinates
        # Compute error
        diff = np.linalg.norm(mp_lmks - spline_lmks, axis=1)

        # NME
        iod = np.linalg.norm(mp_lmks[36] - mp_lmks[45])
        if iod < 1e-6:
            iod = 1.0

        results.append({
            'frame_idx': frame_idx,
            'stride': stride,
            'nme': diff.mean() / iod,
            'rmse_px': np.sqrt(np.mean(diff ** 2)),
            'mae_px': diff.mean(),
        })

    return pd.DataFrame(results)


def quick_visual_comparison(data_dir: Path, stride: int = 4, frame_idx: int = None):
    """
    Create a visual comparison of landmarks from different methods.
    """
    imgs_dir = data_dir / 'imgs'
    img_files = sorted(imgs_dir.glob('frame_*.png'))
    num_frames = len(img_files)

    keyframes = get_keyframe_indices(num_frames, stride)
    intermediates = get_intermediate_indices(keyframes)

    if frame_idx is None:
        frame_idx = intermediates[len(intermediates) // 2]  # Middle frame

    print(f"Visual comparison for frame {frame_idx} (stride={stride})")

    # Load original image
    img_path = imgs_dir / f'frame_{frame_idx+1:05d}.png'
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Detect MediaPipe landmarks (ground truth)
    mp_lmks = detect_mediapipe_landmarks(img_rgb)

    # Load TimeLens landmarks (if available)
    tl_path = data_dir / 'benchmark_results' / f'stride_{stride}' / 'timelens' / 'params'
    if frame_idx in intermediates:
        tl_idx = intermediates.index(frame_idx)
        tl_npz = tl_path / f'frame_{tl_idx:05d}.npz'
        if tl_npz.exists():
            tl_data = np.load(tl_npz, allow_pickle=True)
            if 'lmks_68' in tl_data.files:
                tl_lmks = tl_data['lmks_68']
                if tl_lmks.ndim == 3:
                    tl_lmks = tl_lmks[0]
                # Convert normalized to pixel
                h, w = img.shape[:2]
                if tl_lmks.max() <= 1.5:
                    tl_lmks = tl_lmks * np.array([w, h])
            else:
                tl_lmks = None
        else:
            tl_lmks = None
    else:
        tl_lmks = None

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(img_rgb)

    if mp_lmks is not None:
        ax.scatter(mp_lmks[:, 0], mp_lmks[:, 1], c='green', s=20, label='MediaPipe (GT)', alpha=0.7)

    if tl_lmks is not None:
        ax.scatter(tl_lmks[:, 0], tl_lmks[:, 1], c='blue', s=20, label='TimeLens', alpha=0.7)

    ax.legend()
    ax.set_title(f'Frame {frame_idx}, Stride {stride}')
    ax.axis('off')

    output_path = data_dir / 'benchmark_results' / 'landmark_visual_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", "-d", type=str, required=True)
    parser.add_argument("--strides", type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument("--visual", action="store_true", help="Create visual comparison")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    if args.visual:
        quick_visual_comparison(data_dir, stride=4)
        return

    print(f"Subject: {data_dir.name}")
    print(f"Strides: {args.strides}")

    # For each stride, compare TimeLens stored landmarks to MediaPipe on original frames
    all_results = []

    for stride in args.strides:
        print(f"\n{'='*60}")
        print(f"Stride {stride}")
        print(f"{'='*60}")

        benchmark_dir = data_dir / 'benchmark_results' / f'stride_{stride}'
        timelens_params = benchmark_dir / 'timelens' / 'params'

        if not timelens_params.exists():
            print(f"  No TimeLens results for stride {stride}")
            continue

        imgs_dir = data_dir / 'imgs'
        img_files = sorted(imgs_dir.glob('frame_*.png'))
        num_frames = len(img_files)

        keyframes = get_keyframe_indices(num_frames, stride)
        intermediates = get_intermediate_indices(keyframes)

        # TimeLens comparison
        print(f"  Comparing TimeLens landmarks to MediaPipe...")
        for i, frame_idx in enumerate(tqdm(intermediates, desc="  TimeLens")):
            # Load original image
            img_path = imgs_dir / f'frame_{frame_idx+1:05d}.png'
            if not img_path.exists():
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]

            # Detect MediaPipe (ground truth)
            mp_lmks = detect_mediapipe_landmarks(img_rgb)
            if mp_lmks is None:
                continue

            # Load TimeLens landmarks
            tl_npz = timelens_params / f'frame_{i:05d}.npz'
            if not tl_npz.exists():
                continue

            tl_data = np.load(tl_npz, allow_pickle=True)
            if 'lmks_68' not in tl_data.files:
                continue

            tl_lmks = tl_data['lmks_68']
            if tl_lmks.ndim == 3:
                tl_lmks = tl_lmks[0]
            if tl_lmks.max() <= 1.5:
                tl_lmks = tl_lmks * np.array([w, h])

            # Compute error
            diff = np.linalg.norm(mp_lmks - tl_lmks, axis=1)
            iod = np.linalg.norm(mp_lmks[36] - mp_lmks[45])
            if iod < 1e-6:
                iod = 1.0

            all_results.append({
                'frame_idx': frame_idx,
                'stride': stride,
                'method': 'timelens',
                'nme': diff.mean() / iod,
                'rmse_px': np.sqrt(np.mean(diff ** 2)),
            })

    # Summary
    if all_results:
        df = pd.DataFrame(all_results)
        print("\n" + "="*60)
        print("SUMMARY: TimeLens Landmarks vs MediaPipe Ground Truth")
        print("="*60)

        for stride in args.strides:
            subset = df[df['stride'] == stride]
            if len(subset) > 0:
                print(f"\nStride {stride}: NME={subset['nme'].mean():.4f}, RMSE={subset['rmse_px'].mean():.1f}px")

        output_dir = data_dir / 'benchmark_results' / 'landmark_2d'
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / 'timelens_vs_mediapipe.csv', index=False)
        print(f"\nResults saved to {output_dir / 'timelens_vs_mediapipe.csv'}")


if __name__ == "__main__":
    main()
