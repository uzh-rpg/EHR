#!/usr/bin/env python3
"""
Preprocessing pipeline for EFT tracker.


Outputs (under <data-dir>/output/):
    ETAP/                        Per-interval ETAP track .npz files (ETAP_track_NNNNNN.npz)
    splines/spline_cache.pkl     Fitted B-spline interpolators + smoothed landmarks
    preprocess_meta.json         Metadata (settings used, frame count, etc.)

Usage:
    python preprocess.py --data-dir /path/to/data/FINAL/Subject/Sequence
    python preprocess.py --data-dir /path/to/data/FINAL/Subject/Sequence --force-splines
"""

import os
import sys
import json
import pickle
import argparse
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'
os.environ['EGL_LOG_LEVEL'] = 'fatal'
os.environ['MESA_LOG_LEVEL'] = 'fatal'

# Suppress stderr during noisy imports
_stderr_fd = os.dup(2)
_devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull, 2)

import cv2
import numpy as np
import torch

os.dup2(_stderr_fd, 2)
os.close(_devnull)
os.close(_stderr_fd)


def load_images_from_folder(folder: Path) -> list:
    """Load all images from a folder, sorted by filename."""
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in extensions)
    print(f"  Found {len(files)} images in {folder}")

    images = []
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is not None:
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            print(f"  Warning: Could not load {f}")
    return images


def load_events(events_path: Path) -> np.ndarray:
    """Load events from npz file. Returns Nx4 array [x, y, t, p]."""
    data = np.load(events_path)
    if 'events' in data:
        events = data['events']
    elif 'x' in data and 'y' in data and 't' in data and 'p' in data:
        events = np.stack([data['x'], data['y'], data['t'], data['p']], axis=1)
    else:
        raise ValueError(f"Unknown events format. Keys: {list(data.keys())}")
    return events.astype(np.float64)


def generate_timestamps(num_frames: int, fps: float = 30.0) -> np.ndarray:
    return np.arange(num_frames) / fps


# ─────────────────────────────────────────────────────────────────────
# ETAP tracking
# ─────────────────────────────────────────────────────────────────────

def run_etap_tracking(tracker, frames, events, timestamps, output_dir,
                      bidirectional=True, intra_slices=50):
    """Run ETAP landmark tracking, with per-frame caching."""
    tracks_dir = output_dir / 'ETAP'
    tracks_index = tracks_dir / 'per_frame_tracks_index.txt'

    if tracks_index.exists():
        with open(tracks_index, 'r') as f:
            cached = [Path(line.strip()) for line in f if line.strip()]
        expected = len(frames) - 1
        if len(cached) >= expected:
            print(f"  Cache found: {len(cached)} track files, skipping ETAP")
            return cached

        print(f"  Incomplete cache: {len(cached)}/{expected}, running ETAP...")

    if bidirectional:
        print(f"  Running bidirectional ETAP tracking...")
        tracks = tracker.track_landmarks_bidirectional(
            imgs=frames, events=events, frame_timestamps=timestamps,
            out_dir=output_dir, iters=6, verbose=True,
            intra_slices=intra_slices
        )
    else:
        print(f"  Running forward-only ETAP tracking...")
        tracks = tracker.track_landmarks_per_frame(
            imgs=frames, events=events, frame_timestamps=timestamps,
            out_dir=output_dir, iters=6, verbose=True,
            intra_slices=intra_slices
        )

    # Save index
    with open(tracks_index, 'w') as f:
        for t in tracks:
            f.write(str(t) + '\n')

    return tracks


# ─────────────────────────────────────────────────────────────────────
# Spline fitting
# ─────────────────────────────────────────────────────────────────────

def run_spline_fitting(output_dir, degree=3, smoothing=500.0,
                       event_threshold_px=1.0, frame_threshold_px=0.0,
                       force=False):
    """Fit B-splines to ETAP tracks, with caching."""
    from spline.spline_utils import load_landmark_tracks
    from spline.spline_fit import fit_splines_with_interpolator

    splines_dir = output_dir / 'splines'
    splines_dir.mkdir(parents=True, exist_ok=True)
    spline_cache = splines_dir / 'spline_cache.pkl'
    tracks_dir = output_dir / 'ETAP'

    if spline_cache.exists() and not force:
        print(f"  Loading cached splines...")
        with open(spline_cache, 'rb') as f:
            cache = pickle.load(f)
        print(f"  Loaded {len(cache['interpolators'])} cached splines")
        return cache['smoothed_lmks'], cache['interpolators']

    # Load ETAP tracks
    all_coords, frame_indices = load_landmark_tracks(tracks_dir)
    print(f"  Loaded tracks: {all_coords.shape}")

    # Fit splines
    smoothed_lmks, interpolators = fit_splines_with_interpolator(
        all_coords,
        frame_indices=frame_indices,
        degree=degree,
        smoothing=smoothing,
        event_threshold_px=event_threshold_px,
        frame_threshold_px=frame_threshold_px
    )

    # Cache
    with open(spline_cache, 'wb') as f:
        pickle.dump({
            'smoothed_lmks': smoothed_lmks,
            'interpolators': interpolators,
            'settings': {
                'degree': degree,
                'smoothing': smoothing,
                'event_threshold_px': event_threshold_px,
                'frame_threshold_px': frame_threshold_px,
            }
        }, f)
    print(f"  Splines fitted and cached for {len(interpolators)} landmarks")

    return smoothed_lmks, interpolators


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess: ETAP landmark tracking + B-spline fitting")
    parser.add_argument("--data-dir", "-d", type=str, required=True,
                        help="Data directory (containing imgs/, events/)")
    parser.add_argument("--output-name", type=str, default="output",
                        help="Output folder name")
    parser.add_argument("--intra-slices", type=int, default=50,
                        help="Number of ETAP voxel slices per frame interval")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="Frame rate for timestamp generation")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use")
    parser.add_argument("--no-bidirectional", dest="bidirectional",
                        action="store_false",
                        help="Use single-direction ETAP tracking")
    parser.set_defaults(bidirectional=True)
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--config", type=str, default="config.json",
                        help="Path to config file")

    # Spline settings
    parser.add_argument("--spline-degree", type=int, default=3)
    parser.add_argument("--spline-smoothing", type=float, default=500.0)
    parser.add_argument("--event-threshold", type=float, default=1.0,
                        help="Micro-motion filter threshold (px)")
    parser.add_argument("--frame-threshold", type=float, default=0.0,
                        help="Static frame filter threshold (px)")

    # Force flags
    parser.add_argument("--force-etap", action="store_true",
                        help="Re-run ETAP even if cached")
    parser.add_argument("--force-splines", action="store_true",
                        help="Re-fit splines even if cached")

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    imgs_dir = data_dir / "imgs"
    events_dir = data_dir / "events"
    events_file = events_dir / "events_all.npz"
    output_dir = data_dir / args.output_name

    # Validate
    if not imgs_dir.exists():
        print(f"ERROR: imgs directory not found: {imgs_dir}")
        return 1
    if not events_file.exists():
        print(f"ERROR: events file not found: {events_file}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    print(f">>> Loading configuration...")
    from utils.config import load_config
    cfg = load_config(args.config)
    cfg['device'] = args.device

    # Load images
    print(f"\n>>> Loading images from {imgs_dir}")
    frames = load_images_from_folder(imgs_dir)
    if not frames:
        print("ERROR: No images found!")
        return 1

    original_count = len(frames)
    frame_start = args.frame_start
    frame_end = args.frame_end if args.frame_end is not None else len(frames) - 1
    frame_end = min(frame_end, len(frames) - 1)
    if frame_start > 0 or frame_end < original_count - 1:
        frames = frames[frame_start:frame_end + 1]
        print(f"  Selected frames {frame_start}-{frame_end} ({len(frames)} frames)")
    else:
        print(f"  Loaded {len(frames)} frames, shape: {frames[0].shape}")

    # Load events
    print(f"\n>>> Loading events from {events_file}")
    events = load_events(events_file)
    print(f"  Loaded {len(events):,} events")

    # Auto-detect timestamp units: if t_max > 1e6 it is nanoseconds, divide by 1e9
    t_max = events[:, 2].max()
    if t_max > 1e6:
        events[:, 2] /= 1e9
        print(f"  Timestamps detected as nanoseconds — converted to seconds")
    print(f"  Time range: {events[:, 2].min():.6f}s -> {events[:, 2].max():.6f}s")

    timestamps = generate_timestamps(len(frames), args.fps)
    print(f"  Generated timestamps for {len(timestamps)} frames at {args.fps} FPS")

    # ── Step 1: Initialize tracker (lightweight - MediaPipe + ETAP only) ──
    print(f"\n>>> Initializing tracker")
    from EFT_tracker import EFTTracker
    tracker = EFTTracker(cfg, device=args.device, lightweight=True)
    tracker.set_landmark_detector('mediapipe')

    print(f">>> Loading ETAP model...")
    tracker.load_etap(
        etap_root=cfg['etap_root'],
        ckpt_path=cfg['ckpt_path'],
        device=args.device,
        num_bins=cfg.get('num_bins', 10), 
        num_events=cfg.get('num_events', 20000), # NUmber of events to use for each frame Mixed event density stack
        height=frames[0].shape[0],
        width=frames[0].shape[1]
    )

    # ── Step 2: ETAP tracking ─────────────────────────────────────────
    print("STEP 1: ETAP LANDMARK TRACKING")

    if args.force_etap: # Re do ETAP tracking
        # Clear cache
        tracks_dir = output_dir / 'ETAP'
        idx_file = tracks_dir / 'per_frame_tracks_index.txt'
        if idx_file.exists():
            idx_file.unlink()
        print("  Forced re-run: cleared ETAP cache")

    tracks = run_etap_tracking(
        tracker, frames, events, timestamps, output_dir,
        bidirectional=args.bidirectional,
        intra_slices=args.intra_slices
    )
    print(f"  ETAP complete: {len(tracks)} track files")

    # ── Step 3: Spline fitting ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STEP 2: B-SPLINE FITTING TO ETAP TRACKS")
    print("=" * 70)

    smoothed_lmks, interpolators = run_spline_fitting(
        output_dir,
        degree=args.spline_degree,
        smoothing=args.spline_smoothing,
        event_threshold_px=args.event_threshold,
        frame_threshold_px=args.frame_threshold,
        force=args.force_splines
    )

    # ── Save metadata ─────────────────────────────────────────────────
    meta = {
        'num_frames': len(frames),
        'frame_shape': list(frames[0].shape),
        'frame_start': frame_start,
        'frame_end': frame_end,
        'fps': args.fps,
        'bidirectional': args.bidirectional,
        'intra_slices': args.intra_slices,
        'spline_degree': args.spline_degree,
        'spline_smoothing': args.spline_smoothing,
        'event_threshold_px': args.event_threshold,
        'frame_threshold_px': args.frame_threshold,
        'num_tracks': len(tracks),
        'num_landmarks': len(interpolators),
    }
    with open(output_dir / 'preprocess_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 70)
    print("  PREPROCESSING COMPLETE")
    print("=" * 70)
    print(f"  Output:  {output_dir}")
    print(f"  Tracks:  {len(tracks)} intervals")
    print(f"  Splines: {len(interpolators)} landmarks")
    print(f"  Meta:    {output_dir / 'preprocess_meta.json'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
