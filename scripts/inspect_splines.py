#!/usr/bin/env python3
"""
Inspect and visualize B-spline fits to ETAP-tracked facial landmarks.

Modes:
    overlay     Draw spline landmarks on a video frame (optionally with event background)
    trajectory  Plot X/Y over time for selected landmarks (raw ETAP scatter + spline curve)
    compare     Overlay raw MediaPipe (red) vs spline-smoothed (green) landmarks on a frame
    video       Generate MP4 with spline landmarks, optional sub-frame interpolation

Usage:
    python inspect_splines.py -d /path/to/data --mode overlay --frame 5
    python inspect_splines.py -d /path/to/data --mode trajectory --landmark "4,33,263"
    python inspect_splines.py -d /path/to/data --mode compare --frame 5
    python inspect_splines.py -d /path/to/data --mode video --show-events -o out.mp4
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import splev


# ─────────────────────────────────────────────────────────────────────
# MediaPipe 478 landmark group indices (for color-coded drawing)
# ─────────────────────────────────────────────────────────────────────

FACE_OUTLINE = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
NOSE = [1, 2, 98, 327, 326, 97, 64, 294, 279, 420, 360, 363, 281, 5, 4, 19, 94]

# BGR colours for OpenCV
LANDMARK_GROUPS = {
    'contour':    (FACE_OUTLINE,                (0, 200, 0)),      # green
    'left_eye':   (LEFT_EYE,                    (200, 180, 0)),    # cyan-ish
    'right_eye':  (RIGHT_EYE,                   (200, 180, 0)),
    'left_iris':  (LEFT_IRIS,                   (0, 255, 255)),    # yellow
    'right_iris': (RIGHT_IRIS,                  (0, 255, 255)),
    'lips':       (LIPS_OUTER + LIPS_INNER,     (0, 80, 255)),     # red-orange
    'nose':       (NOSE,                        (255, 0, 200)),    # magenta
}

_GROUPED_IDS = set()
for _ids, _ in LANDMARK_GROUPS.values():
    _GROUPED_IDS.update(_ids)

DEFAULT_COLOR = (200, 200, 200)  # light grey for ungrouped landmarks


# ─────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────

def load_spline_cache(data_dir, output_name='output'):
    path = Path(data_dir) / output_name / 'splines' / 'spline_cache.pkl'
    if not path.exists():
        print(f"ERROR: Spline cache not found: {path}")
        print(f"       Run:  python preprocess.py --data-dir {data_dir}")
        sys.exit(1)
    with open(path, 'rb') as f:
        cache = pickle.load(f)
    return cache['smoothed_lmks'], cache['interpolators'], cache.get('settings', {})


def load_etap_tracks(data_dir, output_name='output'):
    etap_dir = Path(data_dir) / output_name / 'ETAP'
    if not etap_dir.exists():
        print(f"ERROR: ETAP tracks directory not found: {etap_dir}")
        sys.exit(1)
    npz_files = sorted(etap_dir.glob('ETAP_track_*.npz'))
    if not npz_files:
        print(f"ERROR: No ETAP_track_*.npz files found in {etap_dir}")
        sys.exit(1)
    return npz_files


def load_images(data_dir):
    imgs_dir = Path(data_dir) / 'imgs'
    if not imgs_dir.exists():
        print(f"ERROR: imgs directory not found: {imgs_dir}")
        sys.exit(1)
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    files = sorted(f for f in imgs_dir.iterdir() if f.suffix.lower() in extensions)
    return files


def load_image_at(image_files, idx):
    """Load a single image by index (BGR for OpenCV)."""
    if idx < 0 or idx >= len(image_files):
        print(f"ERROR: Frame index {idx} out of range [0, {len(image_files) - 1}]")
        sys.exit(1)
    img = cv2.imread(str(image_files[idx]))
    if img is None:
        print(f"ERROR: Could not read image: {image_files[idx]}")
        sys.exit(1)
    return img


def load_events(data_dir):
    events_file = Path(data_dir) / 'events' / 'events_all.npz'
    if not events_file.exists():
        return None
    data = np.load(events_file)
    if 'events' in data:
        events = data['events']
    elif 'x' in data and 'y' in data and 't' in data and 'p' in data:
        events = np.stack([data['x'], data['y'], data['t'], data['p']], axis=1)
    else:
        print(f"WARNING: Unknown events format. Keys: {list(data.keys())}")
        return None
    return events.astype(np.float64)


def load_meta(data_dir, output_name='output'):
    path = Path(data_dir) / output_name / 'preprocess_meta.json'
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


# ─────────────────────────────────────────────────────────────────────
# Spline evaluation
# ─────────────────────────────────────────────────────────────────────

def evaluate_splines(interpolators, time, t_min, t_max):
    """Evaluate all landmark splines at an arbitrary time.
    Returns (N, 2) array in pixel coordinates."""
    num_lmks = len(interpolators)
    lmks = np.zeros((num_lmks, 2), dtype=np.float32)
    t_range = t_max - t_min
    if t_range <= 0:
        u = 0.0
    else:
        u = float(np.clip((time - t_min) / t_range, 0.0, 1.0))
    for lid, tck in enumerate(interpolators):
        if tck is not None:
            xy = splev(u, tck)
            lmks[lid, 0] = xy[0]
            lmks[lid, 1] = xy[1]
    return lmks


# ─────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────

def draw_landmarks_grouped(img, landmarks, radius=2, thickness=-1):
    """Draw 478 landmarks color-coded by facial region."""
    drawn = set()
    for group_name, (indices, color) in LANDMARK_GROUPS.items():
        for idx in indices:
            if idx >= len(landmarks):
                continue
            x, y = int(round(landmarks[idx, 0])), int(round(landmarks[idx, 1]))
            cv2.circle(img, (x, y), radius, color, thickness, cv2.LINE_AA)
            drawn.add(idx)
    # Remaining landmarks in default color
    for idx in range(len(landmarks)):
        if idx in drawn:
            continue
        x, y = int(round(landmarks[idx, 0])), int(round(landmarks[idx, 1]))
        cv2.circle(img, (x, y), max(1, radius - 1), DEFAULT_COLOR, thickness, cv2.LINE_AA)


def draw_landmarks_plain(img, landmarks, color, radius=2, thickness=-1):
    """Draw all landmarks in a single color."""
    for idx in range(len(landmarks)):
        x, y = int(round(landmarks[idx, 0])), int(round(landmarks[idx, 1]))
        cv2.circle(img, (x, y), radius, color, thickness, cv2.LINE_AA)


def make_event_image(events, t_start, t_end, H, W):
    """Render event accumulation image for a time window.
    Positive events -> blue channel, negative -> red channel (BGR)."""
    if events is None:
        return np.zeros((H, W, 3), dtype=np.uint8)

    t = events[:, 2]
    i0 = int(np.searchsorted(t, t_start, side='left'))
    i1 = int(np.searchsorted(t, t_end, side='right'))
    ev = events[i0:i1]

    if len(ev) == 0:
        return np.zeros((H, W, 3), dtype=np.uint8)

    x = ev[:, 0].astype(np.int32)
    y = ev[:, 1].astype(np.int32)
    p = ev[:, 3]

    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    x, y, p = x[valid], y[valid], p[valid]

    img = np.zeros((H, W, 3), dtype=np.float32)
    pos = p > 0
    neg = ~pos

    # Blue channel for positive, red for negative
    np.add.at(img[:, :, 0], (y[pos], x[pos]), 1.0)
    np.add.at(img[:, :, 2], (y[neg], x[neg]), 1.0)

    for c in [0, 2]:
        ch_max = img[:, :, c].max()
        if ch_max > 0:
            img[:, :, c] /= ch_max

    return (img * 255).astype(np.uint8)


def add_text(img, text, pos=(10, 30), scale=0.7, color=(255, 255, 255), thickness=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def show_or_save(img, output_path, window_name='inspect_splines'):
    """Display image interactively or save to a default file."""
    if output_path:
        cv2.imwrite(str(output_path), img)
        print(f"  Saved: {output_path}")
    else:
        default_path = f"/home/samuel/data/FINAL/tmp/{window_name}.png"
        Path(default_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(default_path, img)
        print(f"  Saved: {default_path}  (use -o to specify output path)")


# ─────────────────────────────────────────────────────────────────────
# Landmark argument parsing
# ─────────────────────────────────────────────────────────────────────

def parse_landmark_arg(landmark_str):
    """Parse landmark specification: '13', '10-15', '4,33,263'."""
    if landmark_str is None:
        return [4]  # nose tip
    landmarks = []
    for part in landmark_str.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-', 1)
            landmarks.extend(range(int(start), int(end) + 1))
        else:
            landmarks.append(int(part))
    return landmarks


# ─────────────────────────────────────────────────────────────────────
# Mode: overlay
# ─────────────────────────────────────────────────────────────────────

def mode_overlay(args):
    smoothed_lmks, interpolators, settings = load_spline_cache(args.data_dir, args.output_name)
    image_files = load_images(args.data_dir)
    num_frames = smoothed_lmks.shape[0]
    frame_idx = args.frame if args.frame is not None else 0

    if frame_idx < 0 or frame_idx >= num_frames:
        print(f"ERROR: Frame {frame_idx} out of range [0, {num_frames - 1}]")
        return 1

    img = load_image_at(image_files, frame_idx)
    H, W = img.shape[:2]

    if args.show_events:
        events = load_events(args.data_dir)
        fps = args.fps
        t_start = frame_idx / fps
        t_end = (frame_idx + 1) / fps
        ev_img = make_event_image(events, t_start, t_end, H, W)
        # Blend: 40% frame + 60% events
        canvas = cv2.addWeighted(img, 0.4, ev_img, 0.6, 0)
    else:
        canvas = img.copy()

    lmks = smoothed_lmks[frame_idx]  # (478, 2)
    draw_landmarks_grouped(canvas, lmks, radius=2)
    add_text(canvas, f"Frame {frame_idx} / {num_frames - 1}  [spline overlay]", pos=(10, 30))

    show_or_save(canvas, args.output)
    return 0


# ─────────────────────────────────────────────────────────────────────
# Mode: trajectory
# ─────────────────────────────────────────────────────────────────────

def mode_trajectory(args):
    import matplotlib
    matplotlib.use('Agg')  # headless-safe
    import matplotlib.pyplot as plt

    smoothed_lmks, interpolators, settings = load_spline_cache(args.data_dir, args.output_name)
    track_files = load_etap_tracks(args.data_dir, args.output_name)
    landmark_ids = parse_landmark_arg(args.landmark)
    num_frames = smoothed_lmks.shape[0]
    fps = args.fps

    # Validate landmark indices
    max_lmk = smoothed_lmks.shape[1] - 1
    for lid in landmark_ids:
        if lid < 0 or lid > max_lmk:
            print(f"ERROR: Landmark {lid} out of range [0, {max_lmk}]")
            return 1

    # Extract raw ETAP trajectories per landmark
    raw_data = {lid: {'x': [], 'y': [], 't': []} for lid in landmark_ids}
    for i, f in enumerate(track_files):
        data = np.load(f)
        coords = data['coords']  # (1, T, 478, 2)
        t0, t1 = float(data['t0']), float(data['t1'])
        T = coords.shape[1]
        sub_times = np.linspace(t0, t1, num=T, endpoint=False)
        # Convert time to frame index
        frame_times = sub_times * fps

        for lid in landmark_ids:
            lmk_coords = coords[0, :, lid, :]  # (T, 2)
            raw_data[lid]['x'].append(lmk_coords[:, 0])
            raw_data[lid]['y'].append(lmk_coords[:, 1])
            raw_data[lid]['t'].append(frame_times)

    for lid in landmark_ids:
        raw_data[lid]['x'] = np.concatenate(raw_data[lid]['x'])
        raw_data[lid]['y'] = np.concatenate(raw_data[lid]['y'])
        raw_data[lid]['t'] = np.concatenate(raw_data[lid]['t'])

    # Evaluate spline densely
    t_min = 0.0
    t_max = (num_frames - 1) / fps
    dense_n = num_frames * 10
    dense_times_sec = np.linspace(t_min, t_max, dense_n)
    dense_frames = dense_times_sec * fps

    spline_curves = {}
    for lid in landmark_ids:
        tck = interpolators[lid]
        if tck is None:
            spline_curves[lid] = (np.zeros(dense_n), np.zeros(dense_n))
            continue
        u_vals = np.clip((dense_times_sec - t_min) / (t_max - t_min), 0, 1)
        xy = splev(u_vals, tck)
        spline_curves[lid] = (np.asarray(xy[0]), np.asarray(xy[1]))

    # Plot
    n_lmks = len(landmark_ids)
    fig, axes = plt.subplots(2, 1, figsize=(14, 4 + 2 * n_lmks), sharex=True)

    colors = plt.cm.tab10(np.linspace(0, 1, max(n_lmks, 1)))

    for i, lid in enumerate(landmark_ids):
        c = colors[i]
        rd = raw_data[lid]
        sc = spline_curves[lid]

        # X subplot
        axes[0].scatter(rd['t'], rd['x'], s=1, alpha=0.15, color='grey', rasterized=True)
        axes[0].plot(dense_frames, sc[0], color=c, linewidth=1.5, label=f'LM {lid}')

        # Y subplot
        axes[1].scatter(rd['t'], rd['y'], s=1, alpha=0.15, color='grey', rasterized=True)
        axes[1].plot(dense_frames, sc[1], color=c, linewidth=1.5, label=f'LM {lid}')

    # Frame boundaries
    for fi in range(num_frames):
        axes[0].axvline(fi, color='#cccccc', linewidth=0.3, zorder=0)
        axes[1].axvline(fi, color='#cccccc', linewidth=0.3, zorder=0)

    axes[0].set_ylabel('X (px)')
    axes[1].set_ylabel('Y (px)')
    axes[1].set_xlabel('Frame index')
    axes[0].set_title('Landmark trajectories: raw ETAP (grey) vs B-spline (colored)')
    axes[0].legend(loc='upper right', fontsize=8)
    axes[1].legend(loc='upper right', fontsize=8)
    axes[1].invert_yaxis()  # image coords: y increases downward

    plt.tight_layout()

    if args.output:
        out = args.output
    else:
        out = '/home/samuel/data/FINAL/tmp/inspect_splines_trajectory.png'
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    print(f"  Saved: {out}" + ("  (use -o to specify output path)" if not args.output else ""))
    plt.close()
    return 0


# ─────────────────────────────────────────────────────────────────────
# Mode: compare
# ─────────────────────────────────────────────────────────────────────

def mode_compare(args):
    smoothed_lmks, interpolators, settings = load_spline_cache(args.data_dir, args.output_name)
    track_files = load_etap_tracks(args.data_dir, args.output_name)
    image_files = load_images(args.data_dir)
    num_frames = smoothed_lmks.shape[0]
    frame_idx = args.frame if args.frame is not None else 0

    if frame_idx < 0 or frame_idx >= num_frames:
        print(f"ERROR: Frame {frame_idx} out of range [0, {num_frames - 1}]")
        return 1

    img = load_image_at(image_files, frame_idx)
    H, W = img.shape[:2]

    # Raw MediaPipe landmarks (the query points at frame start)
    if frame_idx < len(track_files):
        data = np.load(track_files[frame_idx])
        raw_lmks = data['landmarks']  # (478, 2) - MediaPipe detection
    else:
        print(f"WARNING: No ETAP track for frame {frame_idx}, using spline only")
        raw_lmks = None

    spline_lmks = smoothed_lmks[frame_idx]  # (478, 2)

    if args.side_by_side:
        # Side-by-side: left = raw, right = spline
        canvas = np.zeros((H, W * 2, 3), dtype=np.uint8)
        left = img.copy()
        right = img.copy()

        if raw_lmks is not None:
            draw_landmarks_plain(left, raw_lmks, color=(0, 0, 255), radius=2)
        draw_landmarks_grouped(right, spline_lmks, radius=2)

        add_text(left, "MediaPipe raw", pos=(10, 30), color=(0, 0, 255))
        add_text(right, "Spline smoothed", pos=(10, 30), color=(0, 255, 0))

        canvas[:, :W] = left
        canvas[:, W:] = right
    else:
        # Overlay both on same frame
        canvas = img.copy()
        if raw_lmks is not None:
            draw_landmarks_plain(canvas, raw_lmks, color=(0, 0, 255), radius=3)
        draw_landmarks_plain(canvas, spline_lmks, color=(0, 255, 0), radius=2)

        add_text(canvas, f"Frame {frame_idx}  Red=MediaPipe  Green=Spline", pos=(10, 30))

    show_or_save(canvas, args.output)
    return 0


# ─────────────────────────────────────────────────────────────────────
# Mode: video
# ─────────────────────────────────────────────────────────────────────

def mode_video(args):
    smoothed_lmks, interpolators, settings = load_spline_cache(args.data_dir, args.output_name)
    image_files = load_images(args.data_dir)
    num_frames = smoothed_lmks.shape[0]
    fps = args.fps
    sub_frames = max(1, args.sub_frames)

    events = None
    if args.show_events:
        events = load_events(args.data_dir)
        if events is None:
            print("WARNING: --show-events set but no events found, using frames only")

    # Output path
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = Path(args.data_dir) / args.output_name / 'splines' / 'spline_inspection.mp4'
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Get image dimensions from first frame
    first_img = load_image_at(image_files, 0)
    H, W = first_img.shape[:2]
    del first_img

    output_fps = fps * sub_frames
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, output_fps, (W, H))
    if not writer.isOpened():
        print(f"ERROR: Could not open video writer for {out_path}")
        return 1

    t_min = 0.0
    t_max = (num_frames - 1) / fps

    print(f"  Generating video: {num_frames} frames x {sub_frames} sub-frames = {num_frames * sub_frames} total")
    print(f"  Output: {out_path}  ({output_fps:.1f} fps, {W}x{H})")

    from tqdm import tqdm
    total_written = 0

    for fi in tqdm(range(num_frames), desc='Frames'):
        img = load_image_at(image_files, fi)

        for si in range(sub_frames):
            t_sec = (fi + si / sub_frames) / fps
            lmks = evaluate_splines(interpolators, t_sec, t_min, t_max)

            if events is not None:
                dt = 1.0 / (fps * sub_frames)
                ev_img = make_event_image(events, t_sec - dt / 2, t_sec + dt / 2, H, W)
                canvas = cv2.addWeighted(img, 0.4, ev_img, 0.6, 0)
            else:
                canvas = img.copy()

            draw_landmarks_grouped(canvas, lmks, radius=2)
            add_text(canvas, f"F{fi} s{si}  t={t_sec:.4f}s", pos=(10, 30), scale=0.6)

            writer.write(canvas)
            total_written += 1

    writer.release()
    print(f"  Done: {total_written} frames written to {out_path}")
    return 0


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Inspect and visualize B-spline fits to ETAP-tracked facial landmarks")

    parser.add_argument("--data-dir", "-d", type=str, required=True,
                        help="Path to data directory (containing imgs/, events/)")
    parser.add_argument("--mode", "-m", type=str, required=True,
                        choices=["overlay", "trajectory", "compare", "video"],
                        help="Visualization mode")
    parser.add_argument("--frame", "-f", type=int, default=None,
                        help="Frame index (overlay/compare modes, default: 0)")
    parser.add_argument("--landmark", "-l", type=str, default=None,
                        help="Landmark index or range for trajectory mode (e.g. '4', '10-15', '4,33,263')")
    parser.add_argument("--show-events", action="store_true",
                        help="Overlay event accumulation as background")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output file path (default: display interactively)")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="Frame rate (default: 30)")
    parser.add_argument("--output-name", type=str, default="output",
                        help="Output folder name within data-dir (default: 'output')")
    parser.add_argument("--side-by-side", action="store_true",
                        help="Side-by-side layout in compare mode")
    parser.add_argument("--sub-frames", type=int, default=2,
                        help="Sub-frame interpolation steps per interval in video mode (default: 2)")

    args = parser.parse_args()

    # Validate data dir
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"ERROR: Data directory not found: {data_dir}")
        return 1

    print(f">>> inspect_splines  mode={args.mode}  data={data_dir}")

    if args.mode == 'overlay':
        return mode_overlay(args)
    elif args.mode == 'trajectory':
        return mode_trajectory(args)
    elif args.mode == 'compare':
        return mode_compare(args)
    elif args.mode == 'video':
        return mode_video(args)
    else:
        print(f"ERROR: Unknown mode '{args.mode}'")
        return 1


if __name__ == '__main__':
    sys.exit(main())
