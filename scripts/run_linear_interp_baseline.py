#!/usr/bin/env python3
"""
Linear Interpolation Baseline for FLAME coefficients.

Takes DECA baseline output (params/) and generates intermediate frames
by linearly interpolating FLAME coefficients between keyframes.

Usage:
    python run_linear_interp_baseline.py --input /path/to/DECA_Baseline --num-intermediates 7
"""

import os
import sys
import argparse
from pathlib import Path

# Suppress warnings before imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'

import cv2
import numpy as np
import torch
from tqdm import tqdm

from EFT_tracker import EFTTracker
from utils.config import load_config
from utils.graphics_utils import fov_to_focal, build_intrinsics, batch_perspective_projection, \
                                 batch_verts_clip_to_ndc


def render_with_camera(tracker, shape, exp, head_pose, jaw_pose, neck_pose, eye_pose,
                        texture, light, cam, fov, device):
    """
    Render FLAME mesh with the estimated camera pose (camera moves with head).
    """
    with torch.no_grad():
        from utils.graphics_utils import euler_angles_to_rotation_vector

        # Convert to tensors
        shape_t = torch.from_numpy(shape).float().to(device)
        exp_t = torch.from_numpy(exp).float().to(device)
        head_pose_t = torch.from_numpy(head_pose).float().to(device)
        jaw_t = torch.from_numpy(jaw_pose).float().to(device)
        neck_t = torch.from_numpy(neck_pose).float().to(device)
        eye_t = torch.from_numpy(eye_pose).float().to(device)
        texture_t = torch.from_numpy(texture).float().to(device)
        light_t = torch.from_numpy(light).float().to(device)

        # Generate FLAME mesh with estimated head pose
        vertices, _, _ = tracker.flame(
            shape_params=shape_t,
            expression_params=exp_t,
            head_pose_params=head_pose_t,
            jaw_pose_params=jaw_t,
            neck_pose_params=neck_t,
            eye_pose_params=eye_t
        )

        # Use estimated camera pose
        # cam is [1, 6] with euler angles + translation
        cam_t = torch.from_numpy(cam).float().to(device)

        # Convert euler angles to rotation vector for projection
        euler_rotation = cam_t[:, :3]
        rotation_vector = euler_angles_to_rotation_vector(euler_rotation)
        camera_pose = torch.cat([rotation_vector, cam_t[:, 3:]], dim=-1)

        # Use estimated FOV
        fov_t = torch.from_numpy(fov).float().to(device) if isinstance(fov, np.ndarray) else torch.tensor([fov]).float().to(device)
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
        rendered = tracker.flame_texture_render(vertices, verts_ndc_3d, texture_t, light_t)
        rendered = rendered['images'][:, :3, :, :]  # RGBA to RGB
        rendered = rendered.permute(0, 2, 3, 1).detach().cpu().numpy()
        rendered = np.clip(rendered * 255, 0, 255).astype(np.uint8)

        return rendered[0]


def load_params(params_dir: Path):
    """Load all params files and return dict of {frame_idx: params}."""
    params_dir = Path(params_dir)
    params_files = sorted(params_dir.glob("frame_*.npz"))

    params_dict = {}
    for f in params_files:
        # Extract frame index from filename (frame_00000.npz -> 0)
        frame_idx = int(f.stem.split('_')[1])
        data = np.load(f, allow_pickle=True)
        params_dict[frame_idx] = {key: data[key] for key in data.files}

    return params_dict


def interpolate_params(params_a, params_b, alpha):
    """
    Linearly interpolate between two parameter dicts.
    alpha=0 -> params_a, alpha=1 -> params_b
    """
    interp = {}

    # Keys to interpolate (including camera and head pose)
    interp_keys = ['exp', 'jaw_pose', 'neck_pose', 'eye_pose', 'light', 'head_pose', 'cam', 'fov']

    # Keys to copy from params_a (don't interpolate)
    copy_keys = ['shape', 'tex', 'texture']

    for key in interp_keys:
        if key in params_a and key in params_b:
            interp[key] = params_a[key] * (1 - alpha) + params_b[key] * alpha

    for key in copy_keys:
        if key in params_a:
            interp[key] = params_a[key].copy()

    return interp


def find_valid_neighbors(frame_idx, valid_frames, num_frames):
    """
    Find the nearest valid frames before and after frame_idx.
    Returns (prev_idx, next_idx) or None if not found.
    """
    valid_set = set(valid_frames)

    # Find previous valid frame
    prev_idx = None
    for i in range(frame_idx - 1, -1, -1):
        if i in valid_set:
            prev_idx = i
            break

    # Find next valid frame
    next_idx = None
    for i in range(frame_idx + 1, num_frames):
        if i in valid_set:
            next_idx = i
            break

    return prev_idx, next_idx


def main():
    parser = argparse.ArgumentParser(description="Linear interpolation of FLAME coefficients")
    parser.add_argument("--input", "-i", type=str,
                        default="/home/samuel/data/FINAL/Me/DECA_Baseline",
                        help="Input DECA_Baseline folder (containing params/)")
    parser.add_argument("--output-base", type=str, default=None,
                        help="Output folder (default: sibling Linear_Interp_Baseline)")
    parser.add_argument("--num-intermediates", type=int, default=7,
                        help="Number of intermediate frames between keyframes")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use")
    parser.add_argument("--config", type=str, default="config.json",
                        help="Path to config file")

    args = parser.parse_args()

    input_base = Path(args.input)
    params_dir = input_base / "params"

    if not params_dir.exists():
        print(f"ERROR: params directory not found: {params_dir}")
        return 1

    # Set output directory
    if args.output_base:
        output_base = Path(args.output_base)
    else:
        output_base = input_base.parent / "Linear_Interp_Baseline"

    output_imgs = output_base / "imgs"
    output_params = output_base / "params"
    output_imgs.mkdir(parents=True, exist_ok=True)
    output_params.mkdir(parents=True, exist_ok=True)

    # Load config and create tracker (for rendering)
    print(f"\n>>> Initializing tracker for rendering...")
    cfg = load_config(args.config)
    cfg['device'] = args.device
    cfg['use_matting'] = False  # Don't need matting for rendering

    tracker = EFTTracker(cfg, device=args.device)

    # Load all params
    print(f"\n>>> Loading params from {params_dir}")
    all_params = load_params(params_dir)

    if len(all_params) == 0:
        print("ERROR: No params files found!")
        return 1

    frame_indices = sorted(all_params.keys())
    num_keyframes = len(frame_indices)
    print(f">>> Found {num_keyframes} keyframes: {frame_indices[0]} to {frame_indices[-1]}")

    # Check for gaps and fill them by interpolation
    print(f"\n>>> Checking for missing keyframes...")
    full_range = set(range(frame_indices[0], frame_indices[-1] + 1))
    missing = full_range - set(frame_indices)

    if missing:
        print(f"    {len(missing)} missing frames detected, will interpolate to fill gaps")

        # Fill missing frames by interpolating between neighbors
        for miss_idx in sorted(missing):
            prev_idx, next_idx = find_valid_neighbors(miss_idx, frame_indices, frame_indices[-1] + 1)

            if prev_idx is not None and next_idx is not None:
                # Interpolate between prev and next
                alpha = (miss_idx - prev_idx) / (next_idx - prev_idx)
                all_params[miss_idx] = interpolate_params(
                    all_params[prev_idx], all_params[next_idx], alpha
                )
                frame_indices.append(miss_idx)
            elif prev_idx is not None:
                # Only have previous, copy it
                all_params[miss_idx] = {k: v.copy() for k, v in all_params[prev_idx].items()}
                frame_indices.append(miss_idx)
            elif next_idx is not None:
                # Only have next, copy it
                all_params[miss_idx] = {k: v.copy() for k, v in all_params[next_idx].items()}
                frame_indices.append(miss_idx)

        frame_indices = sorted(frame_indices)
        print(f"    Filled gaps, now have {len(frame_indices)} keyframes")

    # Generate intermediates
    num_intermediates = args.num_intermediates
    total_output_frames = (len(frame_indices) - 1) * (num_intermediates + 1) + 1

    print(f"\n>>> Generating {num_intermediates} intermediates between each keyframe pair")
    print(f">>> Total output frames: {total_output_frames}")
    print(f">>> Output: {output_imgs}")

    pbar = tqdm(total=total_output_frames, desc="Rendering frames")

    output_idx = 0

    for i in range(len(frame_indices)):
        frame_idx = frame_indices[i]
        params = all_params[frame_idx]

        # Render keyframe with estimated camera
        rendered = render_with_camera(
            tracker=tracker,
            shape=params['shape'],
            exp=params['exp'],
            head_pose=params['head_pose'],
            jaw_pose=params['jaw_pose'],
            neck_pose=params['neck_pose'],
            eye_pose=params['eye_pose'],
            texture=params['texture'],
            light=params['light'],
            cam=params['cam'],
            fov=params['fov'],
            device=args.device
        )

        rendered_bgr = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_imgs / f"frame_{output_idx:05d}.png"), rendered_bgr)
        np.savez_compressed(output_params / f"frame_{output_idx:05d}.npz", **params)

        output_idx += 1
        pbar.update(1)

        # Generate intermediates (if not last keyframe)
        if i < len(frame_indices) - 1:
            next_frame_idx = frame_indices[i + 1]
            next_params = all_params[next_frame_idx]

            for inter_idx in range(1, num_intermediates + 1):
                alpha = inter_idx / (num_intermediates + 1)

                # Interpolate params
                interp_params = interpolate_params(params, next_params, alpha)

                # Render interpolated frame with interpolated camera
                rendered = render_with_camera(
                    tracker=tracker,
                    shape=interp_params['shape'],
                    exp=interp_params['exp'],
                    head_pose=interp_params['head_pose'],
                    jaw_pose=interp_params['jaw_pose'],
                    neck_pose=interp_params['neck_pose'],
                    eye_pose=interp_params['eye_pose'],
                    texture=interp_params['texture'],
                    light=interp_params['light'],
                    cam=interp_params['cam'],
                    fov=interp_params['fov'],
                    device=args.device
                )

                rendered_bgr = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_imgs / f"frame_{output_idx:05d}.png"), rendered_bgr)
                np.savez_compressed(output_params / f"frame_{output_idx:05d}.npz", **interp_params)

                output_idx += 1
                pbar.update(1)

    pbar.close()

    print(f"\n>>> Done!")
    print(f"    Output frames: {output_idx}")
    print(f"    3D head renders: {output_imgs}")
    print(f"    Interpolated params: {output_params}")

    return 0


if __name__ == "__main__":
    sys.exit(main())