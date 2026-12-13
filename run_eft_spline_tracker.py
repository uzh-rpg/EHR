#!/usr/bin/env python3
"""
Run EFT FLAME fitting using preprocessed ETAP tracks and splines.

Requires preprocess.py to have been run first.

Usage:
    python run_eft_spline_tracker.py --data-dir /path/to/data/FINAL/Subject/Sequence
"""

import os
import sys
import argparse
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'
os.environ['EGL_LOG_LEVEL'] = 'fatal'
os.environ['MESA_LOG_LEVEL'] = 'fatal'

_stderr_fd = os.dup(2)
_devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull, 2)

import cv2
import numpy as np
from tqdm import tqdm
from EFT_tracker import EFTTracker
from utils.config import load_config

os.dup2(_stderr_fd, 2)
os.close(_devnull)
os.close(_stderr_fd)


def load_images_from_folder(folder: Path) -> list:
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in extensions)
    images = []
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is not None:
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    print(f"  Loaded {len(images)} images from {folder}")
    return images


def main():
    parser = argparse.ArgumentParser(description="EFT FLAME fitting")
    parser.add_argument("--data-dir", "-d", type=str, required=True)
    parser.add_argument("--output-name", type=str, default="output")
    parser.add_argument("--num-intermediates", type=int, default=7)
    parser.add_argument("--photometric", action="store_true", default=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--no-matting", action="store_true")
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--refit-range", type=str, default=None,
                        help="Refit frames e.g. '8-13'. Clears cached fits for range.")
    parser.add_argument("--keyframe-stride", type=int, default=1,
                        help="Only fit every Nth frame as keyframe (default: 1, all frames)")
    parser.add_argument("--spline-cache", type=str, default=None,
                        help="Path to spline cache (default: <output>/splines/spline_cache.pkl)")
    parser.add_argument("--cm-weight", type=float, default=0.0,
                        help="Contrast maximisation loss weight (0 = disabled, try 0.3–1.0).")
    parser.add_argument("--cm-mode", type=str, default="3d", choices=["2d", "3d"],
                        help="CM warp mode: '3d' = exact 3D FLAME warp (default), '2d' = NDC flow map.")
    parser.add_argument("--cm-only-frames", type=str, default=None,
                        help="Frame range (e.g. '128-136') where CM is the ONLY loss (no landmarks). "
                             "Requires --cm-weight > 0. Use to test CM as sole gradient signal.")
    parser.add_argument("--cm-only", action="store_true",
                        help="Use CM as the only loss for ALL frames (no landmarks anywhere). "
                             "Requires --cm-weight > 0.")
    parser.add_argument("--cm-no-reg", action="store_true",
                        help="Drop ALL regularisation losses when in CM-only mode. "
                             "Pure CM signal only — loss = -IWE_variance. "
                             "Requires --cm-only and --cm-weight > 0.")
    parser.add_argument("--cm-patch", action="store_true",
                        help="Use per-region patch IWEs (mouth, left eye, right eye) "
                             "instead of a single global IWE. Provides targeted gradients "
                             "per facial region. Requires --cm-weight > 0.")
    parser.add_argument("--tags", type=str, default=None,
                        help="Comma-separated extra wandb tags (e.g. 'occlusion,ablation').")
    parser.add_argument("--wandb-project", type=str, default="EFT-tracking",
                        help="W&B project name (default: 'EFT-tracking').")
    parser.add_argument("--no-realign", action="store_true", default=False,
                        help="Disable face alignment (squashes image to 256x256). "
                             "Default is realign=True: face-aligned crops with correct aspect ratio.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = data_dir / args.output_name
    flame_dir = output_dir / "flame_fitting"

    # Spline cache: use explicit path if provided, else look in output_dir
    if args.spline_cache:
        spline_cache = Path(args.spline_cache)
    else:
        spline_cache = output_dir / 'splines' / 'spline_cache.pkl'

    # Validate preprocessing
    if not spline_cache.exists():
        # Also check default location if using custom output_name
        default_spline = data_dir / 'output' / 'splines' / 'spline_cache.pkl'
        if default_spline.exists() and args.output_name != "output":
            spline_cache = default_spline
            print(f"  Using spline cache from default location: {spline_cache}")
        else:
            print(f"ERROR: No preprocessed data found at {spline_cache}")
            print(f"       Run:  python preprocess.py --data-dir {data_dir}")
            return 1

    flame_dir.mkdir(parents=True, exist_ok=True)

    # Handle --refit-range
    if args.refit_range:
        parts = args.refit_range.split('-')
        rs, re = int(parts[0]), int(parts[1]) if len(parts) > 1 else int(parts[0])
        deleted = 0
        for i in range(rs, re + 1):
            p = flame_dir / f'frame_{i:03d}_fit_000.npz'
            if p.exists():
                p.unlink()
                deleted += 1
            for inter in flame_dir.glob(f'frame_{i:03d}_intermediate_*.npz'):
                inter.unlink()
        print(f"Refit range {rs}-{re}: cleared {deleted} cached fits")

    # Load config + images
    cfg = load_config(args.config)
    cfg['device'] = args.device
    cfg['use_matting'] = not args.no_matting

    frames = load_images_from_folder(data_dir / "imgs")
    if not frames:
        return 1

    # Frame range
    frame_end = min(args.frame_end or len(frames) - 1, len(frames) - 1)
    if args.frame_start > 0 or frame_end < len(frames) - 1:
        frames = frames[args.frame_start:frame_end + 1]

    # Init tracker + matting
    tracker = EFTTracker(cfg, device=args.device)
    tracker.set_landmark_detector('mediapipe')

    if cfg.get('use_matting', False):
        from utils.matting_utils import matting_video_frames
        frames = matting_video_frames(tracker.video_matting_model, frames)

    # Parse --cm-only / --cm-only-frames into a set of frame indices
    cm_only_frames = None
    if args.cm_only:
        # Sentinel: all frames — use a set covering the full range
        cm_only_frames = set(range(len(frames)))
        print(f"  CM-only: ALL frames — landmarks masked for entire sequence")
    elif args.cm_only_frames:
        parts = args.cm_only_frames.split('-')
        lo, hi = int(parts[0]), int(parts[1]) if len(parts) > 1 else int(parts[0])
        cm_only_frames = set(range(lo, hi + 1))
        print(f"  CM-only frames: {lo}–{hi} ({len(cm_only_frames)} frames, landmarks masked)")

    # Load events for contrast maximisation (if enabled)
    events_data = None
    if args.cm_weight > 0:
        events_path = data_dir / "events" / "events_all.npz"
        if events_path.exists():
            print(f"  Loading events from {events_path}...")
            ev = np.load(events_path)
            if 'events' in ev:
                e = ev['events']
                events_data = {'x': e[:, 0], 'y': e[:, 1], 't': e[:, 2], 'p': e[:, 3]}
            else:
                events_data = {k: ev[k] for k in ['x', 'y', 't', 'p']}
            print(f"  Loaded {len(events_data['x']):,} events")
        else:
            print(f"  WARNING: --cm-weight={args.cm_weight} but no events at {events_path}")

    extra_tags = [t.strip() for t in args.tags.split(',')] if args.tags else []

    # FLAME fitting
    tracker.track_video_sequence_with_intermediates(
        frames=frames,
        output_dir=flame_dir,
        spline_cache_path=spline_cache,
        num_intermediates=args.num_intermediates,
        photometric_fitting=args.photometric,
        realign=not args.no_realign,
        keyframe_stride=args.keyframe_stride,
        events_data=events_data,
        cm_weight=args.cm_weight,
        cm_mode=args.cm_mode,
        cm_only_frames=cm_only_frames,
        extra_tags=extra_tags,
        wandb_project=args.wandb_project,
        cm_no_reg=args.cm_no_reg,
        cm_patch=args.cm_patch,
    )

    # Collect output images
    output_imgs = output_dir / "imgs"
    output_imgs.mkdir(parents=True, exist_ok=True)
    npz_files = sorted(flame_dir.glob("frame_*.npz"))

    for idx, npz_file in enumerate(tqdm(npz_files, desc="Extracting renders")):
        try:
            data = np.load(npz_file, allow_pickle=True)
            key = 'mesh_rendered' if 'mesh_rendered' in data else 'shape_rendered'
            if key not in data:
                continue
            rendered = data[key]
            if rendered.ndim == 4:
                rendered = rendered[0]
            rendered_bgr = cv2.cvtColor(
                np.clip(rendered, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_imgs / f"frame_{idx:05d}.png"), rendered_bgr)
        except Exception as e:
            print(f"  Warning: {npz_file}: {e}")

    print(f"\nDone. Output: {output_imgs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
