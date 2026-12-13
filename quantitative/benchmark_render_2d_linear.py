#!/usr/bin/env python3
"""
Fair 2D Landmark Benchmark for Linear Interpolation.

Renders FLAME meshes from Linear interpolation params using the EFT renderer
and compares MediaPipe landmarks on rendered images vs aligned original images.

Uses the same aligned original images as EFT for fair comparison.
"""

import os
import sys
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
import torch

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from quantitative.metrics.landmark_reprojection import detect_mediapipe_landmarks
from EFT_tracker import EFTTracker
from utils.config import load_config
from utils.graphics_utils import fov_to_focal, build_intrinsics, batch_perspective_projection, \
                                 batch_verts_clip_to_ndc, euler_angles_to_rotation_vector


# Global tracker cache
_tracker = None


def get_tracker(device='cuda:0'):
    """Get or create EFT tracker (singleton)."""
    global _tracker
    if _tracker is None:
        config_path = Path(__file__).parent / 'config.json'
        cfg = load_config(str(config_path))
        _tracker = EFTTracker(cfg=cfg, device=device)
    return _tracker


def render_linear_params(tracker, params_dict, device='cuda:0'):
    """
    Render FLAME mesh from Linear interpolation params using EFT renderer.
    """
    with torch.no_grad():
        # Convert to tensors
        shape = torch.from_numpy(params_dict['shape']).float().to(device)
        exp = torch.from_numpy(params_dict['exp']).float().to(device)
        head_pose = torch.from_numpy(params_dict['head_pose']).float().to(device)
        jaw_pose = torch.from_numpy(params_dict['jaw_pose']).float().to(device)
        neck_pose = torch.from_numpy(params_dict.get('neck_pose', np.zeros((1, 3)))).float().to(device)
        eye_pose = torch.from_numpy(params_dict.get('eye_pose', np.zeros((1, 6)))).float().to(device)
        texture = torch.from_numpy(params_dict['tex']).float().to(device)
        light = torch.from_numpy(params_dict['light']).float().to(device)
        cam = torch.from_numpy(params_dict['cam']).float().to(device)

        fov = params_dict['fov']
        if isinstance(fov, np.ndarray):
            fov = fov.flatten()[0]
        fov_t = torch.tensor([fov]).float().to(device)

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
        if texture.dim() == 1:
            texture = texture.unsqueeze(0)
        if light.dim() == 1:
            light = light.unsqueeze(0)
        if cam.dim() == 1:
            cam = cam.unsqueeze(0)

        # Decode texture coefficients to albedo image
        albedo = torch.clamp(tracker.flametex(texture), 0.0, 1.0)  # [N, 3, 256, 256]

        # Generate FLAME mesh
        vertices, _, _ = tracker.flame(
            shape_params=shape,
            expression_params=exp,
            head_pose_params=head_pose,
            jaw_pose_params=jaw_pose,
            neck_pose_params=neck_pose,
            eye_pose_params=eye_pose
        )

        # Convert euler angles to rotation vector for projection
        euler_rotation = cam[:, :3]
        rotation_vector = euler_angles_to_rotation_vector(euler_rotation)
        camera_pose = torch.cat([rotation_vector, cam[:, 3:]], dim=-1)

        # Build intrinsics
        focal_length = fov_to_focal(fov=fov_t, sensor_size=tracker.H)
        K = build_intrinsics(focal_length=focal_length, image_size=tracker.H)

        # Project vertices
        verts_clip = batch_perspective_projection(
            verts=vertices,
            camera_pose=camera_pose,
            K=K,
            image_size=tracker.H,
            near=tracker.znear,
            far=tracker.zfar
        )
        verts_ndc_3d = batch_verts_clip_to_ndc(verts_clip)

        # Render textured mesh
        rendered = tracker.flame_texture_render(vertices, verts_ndc_3d, albedo, light)
        rendered = rendered['images'][:, :3, :, :]  # RGBA to RGB
        rendered = rendered.permute(0, 2, 3, 1).detach().cpu().numpy()
        rendered = np.clip(rendered * 255, 0, 255).astype(np.uint8)

        return rendered[0]


def get_keyframe_indices(num_frames: int, stride: int):
    keyframes = list(range(0, num_frames, stride))
    if keyframes[-1] != num_frames - 1:
        keyframes.append(num_frames - 1)
    return keyframes


def get_intermediate_indices(keyframes):
    all_frames = set(range(keyframes[0], keyframes[-1] + 1))
    return sorted(all_frames - set(keyframes))


def compare_linear_rendered_vs_aligned(
    linear_npz_path: str,
    eft_npz_path: str,
    tracker,
    device: str = 'cuda:0'
) -> dict:
    """
    Compare landmarks on rendered Linear mesh vs aligned original image.

    Uses the aligned original image from EFT NPZ for fair comparison.
    """
    # Load Linear params
    linear_data = np.load(linear_npz_path, allow_pickle=True)
    params_dict = {key: linear_data[key] for key in linear_data.files}

    # Load EFT data to get aligned original image
    eft_data = np.load(eft_npz_path, allow_pickle=True)

    if 'img_aligned' not in eft_data.files:
        return None

    img_aligned = eft_data['img_aligned']
    if img_aligned.ndim == 4:
        img_aligned = img_aligned[0]
    img_aligned = img_aligned.astype(np.uint8)

    # Render Linear mesh using EFT renderer
    try:
        rendered = render_linear_params(tracker, params_dict, device=device)
    except Exception as e:
        import traceback
        print(f"\n[ERROR] render_linear_params failed: {e}")
        traceback.print_exc()
        return None

    # Detect landmarks on both
    lmks_aligned = detect_mediapipe_landmarks(img_aligned)
    lmks_rendered = detect_mediapipe_landmarks(rendered)

    if lmks_aligned is None or lmks_rendered is None:
        return None

    # Scale rendered landmarks to 512x512 (from 256x256)
    scale = img_aligned.shape[0] / rendered.shape[0]  # 512/256 = 2
    lmks_rendered_scaled = lmks_rendered * scale

    # Compute error
    diff = np.linalg.norm(lmks_aligned - lmks_rendered_scaled, axis=1)
    iod = np.linalg.norm(lmks_aligned[36] - lmks_aligned[45])
    if iod < 1.0:
        iod = 1.0

    return {
        'nme': diff.mean() / iod,
        'mae_px': diff.mean(),
        'rmse_px': np.sqrt(np.mean(diff ** 2)),
        'max_px': diff.max(),
    }


def run_benchmark(data_dir: Path, strides: list, device: str = 'cuda:0'):
    """Run benchmark for Linear interpolation across all strides."""

    imgs_dir = data_dir / 'imgs'
    img_files = sorted(imgs_dir.glob('frame_*.png'))
    num_frames = len(img_files)

    print(f"Subject: {data_dir.name}")
    print(f"Frames: {num_frames}")
    print(f"Strides: {strides}\n")

    # Initialize tracker once
    tracker = get_tracker(device)

    all_results = []

    for stride in strides:
        print(f"{'='*60}")
        print(f"Stride {stride}")
        print(f"{'='*60}")

        keyframes = get_keyframe_indices(num_frames, stride)
        intermediates = get_intermediate_indices(keyframes)

        linear_params_dir = data_dir / 'benchmark_results' / f'stride_{stride}' / 'linear_interp' / 'params'
        eft_params_dir = data_dir / 'benchmark_results' / f'stride_{stride}' / 'eft' / 'params'

        if not linear_params_dir.exists():
            print(f"  No Linear results for stride {stride}")
            continue

        if not eft_params_dir.exists():
            print(f"  No EFT results for stride {stride} (needed for aligned images)")
            continue

        # Process Linear intermediates
        for frame_idx in tqdm(intermediates, desc=f"  Linear stride {stride}"):
            # Linear NPZ file naming
            linear_npz = linear_params_dir / f'frame_{frame_idx:05d}.npz'

            # Find corresponding EFT NPZ (to get aligned image)
            eft_npz = None
            for i, kf in enumerate(keyframes[:-1]):
                next_kf = keyframes[i + 1]
                if kf < frame_idx < next_kf:
                    offset = frame_idx - kf
                    eft_npz = eft_params_dir / f'frame_{kf:03d}_intermediate_{offset:03d}.npz'
                    break

            if not linear_npz.exists() or eft_npz is None or not eft_npz.exists():
                continue

            result = compare_linear_rendered_vs_aligned(
                str(linear_npz), str(eft_npz), tracker, device=device
            )
            if result is None:
                continue

            result['frame_idx'] = frame_idx
            result['stride'] = stride
            result['method'] = 'linear'
            all_results.append(result)

        # Print stride summary
        stride_results = [r for r in all_results if r['stride'] == stride]
        if stride_results:
            nme_mean = np.mean([r['nme'] for r in stride_results])
            mae_mean = np.mean([r['mae_px'] for r in stride_results])
            print(f"  Linear Results: NME={nme_mean:.4f}, MAE={mae_mean:.2f}px ({len(stride_results)} frames)")

    return pd.DataFrame(all_results)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", "-d", type=str, required=True)
    parser.add_argument("--strides", type=int, nargs='+', default=[2, 4, 8, 16])
    parser.add_argument("--device", type=str, default='cuda:0')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    df = run_benchmark(data_dir, args.strides, args.device)

    if len(df) == 0:
        print("No results!")
        return

    # Save
    output_dir = data_dir / 'benchmark_results' / 'landmark_2d'
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'linear_render_vs_aligned.csv', index=False)

    # Summary
    print("\n" + "="*70)
    print("SUMMARY: Linear Rendered vs Aligned Original (2D Landmark Error)")
    print("="*70)

    for stride in sorted(df['stride'].unique()):
        subset = df[df['stride'] == stride]
        print(f"\nStride {stride}:")
        print(f"  NME:  {subset['nme'].mean():.4f} ± {subset['nme'].std():.4f}")
        print(f"  MAE:  {subset['mae_px'].mean():.2f} ± {subset['mae_px'].std():.2f} px")

    print(f"\nResults saved to {output_dir / 'linear_render_vs_aligned.csv'}")


if __name__ == "__main__":
    main()
