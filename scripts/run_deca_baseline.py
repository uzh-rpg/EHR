#!/usr/bin/env python3
"""
Run DECA/FLAME baseline tracking on a folder of images.
No events, no splines - just monocular FLAME fitting per frame.

Outputs rendered 3D head frames to DECA_Baseline/imgs/

Usage:
    python run_deca_baseline.py --input /path/to/imgs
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


def load_images_from_folder(folder: Path) -> list:
    """Load all images from a folder, sorted by filename."""
    folder = Path(folder)
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}

    files = sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() in extensions
    ])

    print(f"Found {len(files)} images in {folder}")

    images = []
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is not None:
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
        else:
            print(f"Warning: Could not load {f}")

    return images


def main():
    parser = argparse.ArgumentParser(description="Run DECA/FLAME baseline on images")
    parser.add_argument("--input", "-i", type=str,
                        default="/home/samuel/data/FINAL/Me/imgs",
                        help="Input folder containing images")
    parser.add_argument("--output-base", type=str,
                        default="/home/samuel/data/FINAL/Me/DECA_Baseline",
                        help="Output base folder (imgs/ will be created inside)")
    parser.add_argument("--photometric", action="store_true", default=True,
                        help="Use photometric fitting (slower, better quality)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size for processing")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use (cuda:0, cpu, etc.)")
    parser.add_argument("--no-matting", action="store_true",
                        help="Disable background matting")
    parser.add_argument("--config", type=str, default="config.json",
                        help="Path to config file")

    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)
    cfg['device'] = args.device
    cfg['use_matting'] = not args.no_matting

    # Create output directories
    output_base = Path(args.output_base)
    output_imgs = output_base / "imgs"
    output_params = output_base / "params"
    output_imgs.mkdir(parents=True, exist_ok=True)
    output_params.mkdir(parents=True, exist_ok=True)

    # Load images
    print(f"\n>>> Loading images from {args.input}")
    frames = load_images_from_folder(args.input)

    if len(frames) == 0:
        print("ERROR: No images found!")
        return 1

    print(f">>> Loaded {len(frames)} frames")
    print(f">>> Frame shape: {frames[0].shape}")

    # Create tracker
    print(f"\n>>> Initializing DECA/FLAME tracker...")
    tracker = EFTTracker(cfg, device=args.device)
    tracker.set_landmark_detector('mediapipe')

    # Optional: Run matting on frames
    if cfg.get('use_matting', False):
        print(">>> Running background matting...")
        from utils.matting_utils import matting_video_frames
        frames = matting_video_frames(tracker.video_matting_model, frames)

    # Estimate canonical shape
    print(f"\n>>> Estimating canonical shape...")
    shape_code = None
    texture = None

    if not args.photometric:
        MAX_SAMPLE_SIZE = 3
        frames_subset = frames[:MAX_SAMPLE_SIZE]

        with torch.no_grad():
            mean_shape_code = np.zeros([1, tracker.NUM_SHAPE_COEFFICIENTS], dtype=np.float32)
            counter = 0
            for i in range(len(frames_subset)):
                img = frames_subset[i]
                in_dict = tracker.prepare_intermediate_data_from_image(img, realign=True)
                if in_dict is not None:
                    mean_shape_code += in_dict['shape']
                    counter += 1

            if counter > 0:
                mean_shape_code /= counter
                shape_code = mean_shape_code
                print(f"    Canonical shape estimated from {counter} frames")
    else:
        batch_size_canonical = min(args.batch_size, len(frames))
        frame_indices = np.linspace(0, len(frames) - 1, batch_size_canonical, dtype=int)
        frames_subset = [frames[i] for i in frame_indices]

        batch_ret_dict, _ = tracker.run(
            img=frames_subset, realign=True,
            photometric_fitting=True,
            shape_code=None, texture=None,
            temporal_smoothing=False, estimate_canonical=True
        )

        if batch_ret_dict is not None:
            if 'texture' in batch_ret_dict:
                texture = np.copy(batch_ret_dict['texture'][:1])
            shape_code = batch_ret_dict['shape'][:1]
            print(f"    Canonical shape and texture estimated")

    if shape_code is None:
        print("ERROR: Cannot proceed without canonical shape")
        return 1

    # Run tracking and save 3D head renders
    print(f"\n>>> Running DECA/FLAME tracking (photometric={args.photometric})")
    print(f">>> Output: {output_imgs}")

    batch_size = args.batch_size
    total_frames = len(frames)

    pbar = tqdm(total=total_frames, desc="Processing frames")

    # Track last successful render and params for fallback
    last_rendered = None
    last_params = None
    failed_frames = []

    i = 0
    while i < total_frames:
        batch_frames = frames[i : i + batch_size]
        batch_len = len(batch_frames)

        batch_ret_dict, batch_valid_indices = tracker.run(
            img=batch_frames, realign=True,
            photometric_fitting=args.photometric,
            shape_code=shape_code, texture=texture,
            temporal_smoothing=True
        )

        # Track which frames in this batch were processed
        valid_list = list(batch_valid_indices) if batch_ret_dict is not None else []
        valid_set = set(valid_list)

        # Process all frames in the batch
        for local_idx in range(batch_len):
            fid = i + local_idx

            if local_idx in valid_set and batch_ret_dict is not None:
                # Find position in valid results
                j = valid_list.index(local_idx)

                # Extract parameters for this frame
                ret_dict = {}
                for key in batch_ret_dict:
                    ret_dict[key] = batch_ret_dict[key][j:j+1]

                # Use the tracker's original rendered mesh (with estimated camera pose)
                if 'mesh_rendered' in batch_ret_dict:
                    rendered_mesh = batch_ret_dict['mesh_rendered'][j]
                elif 'shape_rendered' in batch_ret_dict:
                    rendered_mesh = batch_ret_dict['shape_rendered'][j]
                else:
                    pbar.write(f"Warning: Frame {fid} has no rendered output")
                    continue

                # Save rendered image
                rendered_mesh = np.clip(rendered_mesh, 0, 255).astype(np.uint8)
                rendered_bgr = cv2.cvtColor(rendered_mesh, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_imgs / f"frame_{fid:05d}.png"), rendered_bgr)

                # Save parameters
                np.savez_compressed(output_params / f"frame_{fid:05d}.npz", **ret_dict)

                # Update last successful render for fallback
                last_rendered = rendered_bgr.copy()
                last_params = {k: v.copy() for k, v in ret_dict.items()}

            else:
                # Frame failed - use previous successful render
                if last_rendered is not None:
                    cv2.imwrite(str(output_imgs / f"frame_{fid:05d}.png"), last_rendered)
                    if last_params is not None:
                        np.savez_compressed(output_params / f"frame_{fid:05d}.npz", **last_params)
                    failed_frames.append(fid)
                else:
                    # No previous frame available (first frame failed)
                    failed_frames.append(fid)
                    pbar.write(f"Warning: Frame {fid} failed and no previous frame available")

        i += batch_size
        pbar.update(batch_len)

    if failed_frames:
        print(f"\n>>> {len(failed_frames)} frames used fallback (copied from previous): {failed_frames[:10]}{'...' if len(failed_frames) > 10 else ''}")

    pbar.close()

    print(f"\n>>> Done!")
    print(f"    3D head renders: {output_imgs}")
    print(f"    FLAME params:    {output_params}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
