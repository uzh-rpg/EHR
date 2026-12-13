#!/usr/bin/env python3
"""
Fair benchmark using 2D landmark reprojection error.

Compares each method's projected landmarks against MediaPipe detections
on the ORIGINAL intermediate frames.

This removes DECA bias since we compare to actual image landmarks.
"""

import os
import sys
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

from quantitative.metrics.landmark_reprojection import (
    detect_mediapipe_landmarks,
    landmark_reprojection_error
)

# FLAME model for projecting 3D landmarks
_flame_model = None
_flame_device = None

def get_flame_model(device='cuda:0'):
    """Get or create FLAME model (singleton)."""
    global _flame_model, _flame_device
    if _flame_model is None or _flame_device != device:
        import torch
        import json
        from submodules.flame_lib.FLAME import FLAME

        config_path = Path(__file__).parent / 'config.json'
        with open(config_path) as f:
            cfg = json.load(f)

        project_root = Path(__file__).parent

        class FLAMEConfig:
            def __init__(self):
                self.flame_model_path = str(project_root / cfg['flame_model_path'])
                self.flame_lmk_embedding_path = str(project_root / cfg['flame_lmk_embedding_path'])
                self.shape_params = 300
                self.expression_params = 100

        _flame_model = FLAME(FLAMEConfig()).to(device)
        _flame_model.eval()
        _flame_device = device

    return _flame_model


def project_flame_to_2d(npz_path: str, image_shape: tuple, device='cuda:0') -> np.ndarray:
    """
    Project FLAME 3D landmarks to 2D using camera parameters.

    The EFT fitting is done on 256x256 images, so we need to scale
    the projection to match the original image size.

    Returns landmarks in pixel coordinates (68, 2).
    """
    import torch

    data = np.load(npz_path, allow_pickle=True)
    flame = get_flame_model(device)

    with torch.no_grad():
        # Load params
        shape = torch.from_numpy(data['shape']).float().to(device)
        exp = torch.from_numpy(data['exp']).float().to(device)
        head_pose = torch.from_numpy(data['head_pose']).float().to(device)
        jaw_pose = torch.from_numpy(data['jaw_pose']).float().to(device)
        neck_pose = torch.from_numpy(data['neck_pose']).float().to(device) if 'neck_pose' in data.files else torch.zeros(1, 3).to(device)
        eye_pose = torch.from_numpy(data['eye_pose']).float().to(device) if 'eye_pose' in data.files else torch.zeros(1, 6).to(device)

        # Ensure batch dimension
        if shape.dim() == 1:
            shape = shape.unsqueeze(0)
        if exp.dim() == 1:
            exp = exp.unsqueeze(0)
        if head_pose.dim() == 1:
            head_pose = head_pose.unsqueeze(0)
        if jaw_pose.dim() == 1:
            jaw_pose = jaw_pose.unsqueeze(0)
        if neck_pose.dim() == 1:
            neck_pose = neck_pose.unsqueeze(0)
        if eye_pose.dim() == 1:
            eye_pose = eye_pose.unsqueeze(0)

        # Get 3D landmarks
        _, landmarks_3d, _ = flame(
            shape_params=shape,
            expression_params=exp,
            head_pose_params=head_pose,
            jaw_pose_params=jaw_pose,
            neck_pose_params=neck_pose,
            eye_pose_params=eye_pose,
        )

        landmarks_3d = landmarks_3d[0].cpu().numpy()  # (68, 3)

    # Target image dimensions
    h_target, w_target = image_shape

    # Camera was fitted on 256x256 squashed image
    fit_size = 256

    if 'K' in data.files:
        K = data['K']
        if K.ndim == 3:
            K = K[0]
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
    else:
        fov = data['fov'].item() if 'fov' in data.files else 12.0
        fx = fy = fit_size / (2 * np.tan(np.radians(fov) / 2))
        cx, cy = fit_size / 2, fit_size / 2

    # Camera extrinsics - cam format is typically [rot_x, rot_y, rot_z, trans_x, trans_y, trans_z]
    # or [scale, tx, ty, tz, ...] depending on implementation
    cam = data['cam'].flatten() if 'cam' in data.files else np.zeros(6)

    # The last value (cam[5]) is typically the z-translation (distance from camera)
    tz = cam[5] if len(cam) > 5 else 0.5
    tx = cam[3] if len(cam) > 3 else 0.0
    ty = cam[4] if len(cam) > 4 else 0.0

    # Transform landmarks (apply translation)
    x = landmarks_3d[:, 0] + tx
    y = landmarks_3d[:, 1] + ty
    z = landmarks_3d[:, 2] + tz

    # Perspective projection in fit_size space
    landmarks_2d_fit = np.zeros((68, 2))
    landmarks_2d_fit[:, 0] = fx * x / z + cx
    landmarks_2d_fit[:, 1] = fy * y / z + cy

    # Scale from fit_size (256x256) to original image size
    # Note: The original image was squashed to 256x256, so we need to unsquash
    scale_x = w_target / fit_size
    scale_y = h_target / fit_size

    landmarks_2d = np.zeros((68, 2))
    landmarks_2d[:, 0] = landmarks_2d_fit[:, 0] * scale_x
    landmarks_2d[:, 1] = landmarks_2d_fit[:, 1] * scale_y

    return landmarks_2d


def get_keyframe_indices(num_frames: int, stride: int):
    """Get keyframe indices for a given stride."""
    keyframes = list(range(0, num_frames, stride))
    if keyframes[-1] != num_frames - 1:
        keyframes.append(num_frames - 1)
    return keyframes


def get_intermediate_indices(keyframes):
    """Get indices of intermediate frames (non-keyframes)."""
    all_frames = set(range(keyframes[0], keyframes[-1] + 1))
    return sorted(all_frames - set(keyframes))


def load_landmarks_from_npz(npz_path: str, image_shape: tuple = None, device: str = 'cuda:0') -> np.ndarray:
    """
    Load 2D landmarks from NPZ file.

    If lmks_68 exists, use those. Otherwise, project FLAME 3D landmarks to 2D.
    """
    data = np.load(npz_path, allow_pickle=True)

    if 'lmks_68' in data.files:
        lmks = data['lmks_68']
        if lmks.ndim == 3:
            lmks = lmks[0]
        return lmks

    # No stored landmarks - project from FLAME
    if image_shape is not None:
        try:
            return project_flame_to_2d(npz_path, image_shape, device)
        except Exception as e:
            return None

    return None


def run_2d_landmark_benchmark(
    data_dir: Path,
    strides: list = [2, 3, 4, 8],
    output_dir: Path = None
):
    """
    Run 2D landmark reprojection benchmark.

    Args:
        data_dir: Path to subject data (e.g., /home/samuel/data/FINAL/4)
        strides: List of strides to evaluate
        output_dir: Where to save results
    """
    if output_dir is None:
        output_dir = data_dir / "benchmark_results" / "landmark_2d"
    output_dir.mkdir(parents=True, exist_ok=True)

    imgs_dir = data_dir / "imgs"
    img_files = sorted(imgs_dir.glob("frame_*.png"))
    num_frames = len(img_files)

    print(f"Subject: {data_dir.name}")
    print(f"Frames: {num_frames}")
    print(f"Strides: {strides}")
    print()

    all_results = []

    for stride in strides:
        print(f"\n{'='*60}")
        print(f"Stride {stride}")
        print(f"{'='*60}")

        keyframes = get_keyframe_indices(num_frames, stride)
        intermediates = get_intermediate_indices(keyframes)

        print(f"  Keyframes: {len(keyframes)}, Intermediates: {len(intermediates)}")

        benchmark_dir = data_dir / "benchmark_results" / f"stride_{stride}"

        methods = {
            'eft': benchmark_dir / "eft" / "params",
            'timelens': benchmark_dir / "timelens" / "params",
            'linear': benchmark_dir / "linear_interp" / "params",
        }

        # Cache detected landmarks on original images
        print("  Detecting landmarks on original frames...")
        detected_cache = {}
        for frame_idx in tqdm(intermediates, desc="  MediaPipe"):
            img_path = imgs_dir / f"frame_{frame_idx+1:05d}.png"
            if not img_path.exists():
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            lmks = detect_mediapipe_landmarks(img_rgb)
            if lmks is not None:
                detected_cache[frame_idx] = {
                    'landmarks': lmks,
                    'image_shape': img.shape[:2]
                }

        print(f"  Detected landmarks on {len(detected_cache)}/{len(intermediates)} frames")

        # Compare each method
        for method_name, params_dir in methods.items():
            if not params_dir.exists():
                print(f"  {method_name}: SKIPPED (no params)")
                continue

            print(f"  Comparing {method_name}...")
            method_results = []

            for frame_idx in tqdm(intermediates, desc=f"    {method_name}"):
                if frame_idx not in detected_cache:
                    continue

                detected = detected_cache[frame_idx]['landmarks']
                img_shape = detected_cache[frame_idx]['image_shape']

                # Find corresponding NPZ file
                if method_name == 'eft':
                    # Find keyframe pair
                    npz_path = None
                    for i, kf in enumerate(keyframes[:-1]):
                        next_kf = keyframes[i + 1]
                        if kf < frame_idx < next_kf:
                            offset = frame_idx - kf
                            npz_path = params_dir / f"frame_{kf:03d}_intermediate_{offset:03d}.npz"
                            break
                elif method_name == 'timelens':
                    # TimeLens outputs only intermediates
                    if frame_idx in intermediates:
                        output_idx = intermediates.index(frame_idx)
                        npz_path = params_dir / f"frame_{output_idx:05d}.npz"
                    else:
                        npz_path = None
                else:  # linear
                    npz_path = params_dir / f"frame_{frame_idx:05d}.npz"

                if npz_path is None or not npz_path.exists():
                    continue

                # Load predicted landmarks (will project from FLAME if needed)
                predicted = load_landmarks_from_npz(str(npz_path), img_shape, device='cuda:0')
                if predicted is None:
                    continue

                # Convert normalized to pixel coords if needed
                h, w = img_shape
                if predicted.max() <= 1.5:  # Likely normalized
                    predicted = predicted * np.array([w, h])

                # Compute error
                try:
                    metrics = landmark_reprojection_error(detected, predicted, img_shape)
                    metrics['frame_idx'] = frame_idx
                    metrics['stride'] = stride
                    metrics['method'] = method_name
                    method_results.append(metrics)
                except Exception as e:
                    pass

            if method_results:
                df = pd.DataFrame(method_results)
                nme_mean = df['landmark_nme'].mean()
                rmse_mean = df['landmark_rmse_px'].mean()
                print(f"    {method_name}: NME={nme_mean:.4f}, RMSE={rmse_mean:.2f}px ({len(method_results)} frames)")
                all_results.extend(method_results)

    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_dir / "landmark_2d_comparison.csv", index=False)
    print(f"\nResults saved to {output_dir / 'landmark_2d_comparison.csv'}")

    # Generate summary
    generate_summary(results_df, output_dir)

    return results_df


def generate_summary(df: pd.DataFrame, output_dir: Path):
    """Generate summary statistics and plots."""

    print("\n" + "="*70)
    print("2D LANDMARK REPROJECTION ERROR SUMMARY")
    print("="*70)

    # Summary table
    summary = df.groupby(['stride', 'method']).agg({
        'landmark_nme': ['mean', 'std'],
        'landmark_rmse_px': ['mean', 'std'],
    }).round(4)

    print("\nNormalized Mean Error (NME) - lower is better:")
    print("-" * 50)

    for stride in sorted(df['stride'].unique()):
        print(f"\nStride {stride}:")
        stride_df = df[df['stride'] == stride]
        for method in ['eft', 'timelens', 'linear']:
            method_df = stride_df[stride_df['method'] == method]
            if len(method_df) > 0:
                nme = method_df['landmark_nme'].mean()
                rmse = method_df['landmark_rmse_px'].mean()
                print(f"  {method:12s}: NME={nme:.4f}, RMSE={rmse:.2f}px")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # NME vs stride
    ax = axes[0]
    for method in ['eft', 'timelens', 'linear']:
        method_df = df[df['method'] == method]
        if len(method_df) > 0:
            means = method_df.groupby('stride')['landmark_nme'].mean()
            ax.plot(means.index, means.values, marker='o', label=method, linewidth=2)

    ax.set_xlabel('Keyframe Stride')
    ax.set_ylabel('NME (Normalized Mean Error)')
    ax.set_title('2D Landmark Error vs Stride\n(lower is better)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # RMSE vs stride
    ax = axes[1]
    for method in ['eft', 'timelens', 'linear']:
        method_df = df[df['method'] == method]
        if len(method_df) > 0:
            means = method_df.groupby('stride')['landmark_rmse_px'].mean()
            ax.plot(means.index, means.values, marker='o', label=method, linewidth=2)

    ax.set_xlabel('Keyframe Stride')
    ax.set_ylabel('RMSE (pixels)')
    ax.set_title('2D Landmark RMSE vs Stride\n(lower is better)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "landmark_2d_comparison.png", dpi=150)
    print(f"\nPlot saved to {output_dir / 'landmark_2d_comparison.png'}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="2D Landmark Reprojection Benchmark")
    parser.add_argument("--data-dir", "-d", type=str, required=True)
    parser.add_argument("--strides", type=int, nargs='+', default=[2, 3, 4, 8])
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    run_2d_landmark_benchmark(data_dir, args.strides)


if __name__ == "__main__":
    main()
