#!/usr/bin/env python3
"""
Visualise events overlaid on EFT FLAME mesh renders.

Events are in original sensor coordinates (W=1080, H=1920 for Alessandro).
shape_rendered is 256x256, projected using a camera fitted on a squashed 256x256 image.
Correct mapping: xi = ex * 256/ORIG_W, yi = ey * 256/ORIG_H.

Usage:
    python viz_events_on_mesh.py --data-dir /home/samuel/data/FINAL/Alessandro \
        --output-name output-baseline --out-dir /home/samuel/data/FINAL/presentations/16-03/events_on_mesh
"""

import argparse
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import subprocess

RENDER_SIZE = 256


def get_frame_timestamps_ns(data_dir: Path):
    """
    Build an array of frame timestamps in nanoseconds from ETAP track files.
    frame_timestamps_ns[i] = timestamp of original frame i.
    """
    etap_dir = data_dir / 'output/ETAP'
    tracks = sorted(etap_dir.glob('ETAP_track_*.npz'))
    if not tracks:
        raise FileNotFoundError(f"No ETAP tracks in {etap_dir}")

    n_frames = len(tracks) + 1
    ts = np.zeros(n_frames, dtype=np.float64)
    for i, f in enumerate(tracks):
        d = np.load(f, allow_pickle=True)
        ts[i] = float(d['t0'])
        ts[i + 1] = float(d['t1'])  # will be overwritten by next, consistent
    return (ts * 1e9).astype(np.int64)  # seconds → nanoseconds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='/home/samuel/data/FINAL/Alessandro')
    p.add_argument('--output-name', default='output-baseline')
    p.add_argument('--out-dir', default='/home/samuel/data/FINAL/presentations/16-03/events_on_mesh2')
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--window-fraction', type=float, default=0.125,
                   help='Fraction of interval to show events for (1/8 by default)')
    p.add_argument('--bg', choices=['rgb', 'mesh', 'side'], default='rgb',
                   help='Background: rgb=squashed RGB (events align perfectly), '
                        'mesh=img_rendered (3D mesh), side=side-by-side both')
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    fit_dir  = data_dir / args.output_name / 'flame_fitting'
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Get sensor dimensions from first RGB frame ---
    rgb_paths = sorted((data_dir / 'imgs').glob('*.png'))
    img0 = Image.open(rgb_paths[0])
    ORIG_W, ORIG_H = img0.size  # PIL: (width, height)
    print(f"RGB frame size: {ORIG_W} x {ORIG_H}  (W x H)")

    # --- Load events ---
    ev = np.load(data_dir / 'events/events_all.npz')
    ex = ev['x'].astype(np.float32)
    ey = ev['y'].astype(np.float32)
    et = ev['t'].astype(np.int64)
    ep = ev['p']
    print(f"Events: {len(ex):,}  x=[{ex.min():.0f},{ex.max():.0f}]  y=[{ey.min():.0f},{ey.max():.0f}]")

    # --- Frame timestamps ---
    frame_ts_ns = get_frame_timestamps_ns(data_dir)
    print(f"Frame timestamps: {len(frame_ts_ns)} frames, "
          f"t0={frame_ts_ns[0]}, t1={frame_ts_ns[-1]}")

    # --- Pre-load all RGB frames (needed for rgb/side background modes) ---
    frames_bgr = [cv2.imread(str(p)) for p in rgb_paths]
    print(f"Loaded {len(frames_bgr)} RGB frames")

    # --- Infer stride once (not per-frame) ---
    kf_files = sorted(fit_dir.glob('frame_*_fit_000.npz'))
    n_kf = len(kf_files)
    n_orig = len(frame_ts_ns) - 1
    stride = max(1, round(n_orig / n_kf)) if n_kf > 0 else 8
    print(f"Inferred stride: {stride}")

    # --- Find all intermediate npz files ---
    int_files = sorted(fit_dir.glob('frame_*_intermediate_*.npz'))
    print(f"Intermediate fits: {len(int_files)}")

    # --- Generate frames ---
    for npz_path in tqdm(int_files, desc='Rendering'):
        d = np.load(npz_path, allow_pickle=True)
        alpha = float(d['intermediate_timestamp'])  # 0..1 within interval

        # Parse keyframe index from filename: frame_KKK_intermediate_III.npz
        stem = npz_path.stem  # e.g. "frame_072_intermediate_003"
        parts = stem.split('_')
        kf_idx = int(parts[1])   # keyframe index (0-based, stride-8 units)
        int_idx = int(parts[3])  # intermediate index 1..7

        orig_frame_kf = kf_idx * stride
        orig_frame_next = min(orig_frame_kf + stride, len(frame_ts_ns) - 1)

        if orig_frame_next >= len(frame_ts_ns):
            continue

        t_kf   = frame_ts_ns[orig_frame_kf]
        t_next = frame_ts_ns[orig_frame_next]
        dt     = t_next - t_kf

        t_centre = t_kf + alpha * dt
        half_window = dt * args.window_fraction / 2
        t0_ev = int(t_centre - half_window)
        t1_ev = int(t_centre + half_window)

        mask = (et >= t0_ev) & (et <= t1_ev)

        # Map event coords to 256x256 (matching squashed projection space)
        xi = (ex[mask] * RENDER_SIZE / ORIG_W).astype(int).clip(0, RENDER_SIZE - 1)
        yi = (ey[mask] * RENDER_SIZE / ORIG_H).astype(int).clip(0, RENDER_SIZE - 1)
        pos = ep[mask] > 0

        # --- Build background frame(s) ---
        orig_frame_idx = min(int(orig_frame_kf + alpha * stride), len(frames_bgr) - 1)
        rgb_sq = cv2.resize(frames_bgr[orig_frame_idx], (RENDER_SIZE, RENDER_SIZE))

        mesh_raw = np.array(d['shape_rendered'])[0]
        if mesh_raw.dtype != np.uint8:
            mesh_raw = (mesh_raw.clip(0, 1) * 255).astype(np.uint8)
        mesh_bgr = cv2.cvtColor(mesh_raw, cv2.COLOR_RGB2BGR)

        def overlay(bg):
            f = bg.copy()
            f[yi[pos],  xi[pos]]  = (0,   0, 255)
            f[yi[~pos], xi[~pos]] = (255, 0,   0)
            return f

        if args.bg == 'rgb':
            frame = overlay(rgb_sq)
        elif args.bg == 'mesh':
            frame = overlay(mesh_bgr)
        else:  # side-by-side
            left  = overlay(rgb_sq)
            right = overlay(mesh_bgr)
            cv2.putText(left,  'RGB+events',  (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,255,255), 1)
            cv2.putText(right, 'Mesh+events', (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,255,255), 1)
            frame = np.hstack([left, right])

        # Save
        out_name = f"{stem}.png"
        cv2.imwrite(str(out_dir / out_name), frame)

    # --- Assemble video ---
    video_path = out_dir.parent / f'{out_dir.name}.mp4'
    print(f"\nAssembling video: {video_path}")
    subprocess.run([
        'ffmpeg', '-y', '-framerate', str(args.fps),
        '-pattern_type', 'glob',
        '-i', str(out_dir / 'frame_*.png'),
        '-c:v', 'libopenh264', '-pix_fmt', 'yuv420p',
        str(video_path)
    ], check=True)
    print(f"Done: {video_path}")


if __name__ == '__main__':
    main()
