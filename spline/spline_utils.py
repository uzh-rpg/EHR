from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.interpolate import splprep, splev, interp1d


def fit_bspline(
    coords: np.ndarray,
    degree: int = 3,
    smoothing: float = 500.0,
    n_eval: int | None = None
) -> Tuple[np.ndarray, object]:
    """
    Fit a smooth B-spline to 2D coordinate data.

    coords : np.ndarray
        Input coordinates of shape (N, 2) where N is the number of points.
    degree : int
        Degree of the spline. Default 3.
    smoothing : float
        Smoothing factor. Default 500.0.
    n_eval : int | None
        Number of points to evaluate spline at. If None, uses len(coords).
    
    Returns
    -------
    smooth_coords : np.ndarray
        Smoothed coordinates of shape (n_eval, 2).
    tck : object
        Spline representation (can be used with eval_bspline).
    """
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (N, 2), got {coords.shape}")
    
    N = len(coords)
    if N <= degree:
        raise ValueError(f"Need at least {degree + 1} points for degree {degree}, got {N}")
    
    # Fit using uniform parameter values
    u_fit = np.linspace(0, 1, N)
    tck, _ = splprep([coords[:, 0], coords[:, 1]], u=u_fit, k=degree, s=smoothing)
    
    # Evaluate at requested number of points
    if n_eval is None:
        n_eval = N
    u_eval = np.linspace(0, 1, n_eval)
    smooth_coords = np.array(splev(u_eval, tck)).T
    
    return smooth_coords, tck


def eval_bspline(tck: object, n_points: int) -> np.ndarray:
    u = np.linspace(0, 1, n_points)
    coords = np.array(splev(u, tck)).T
    return coords

def fit_linear_interpolation(coords: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation evaluated on the original t."""
    f = interp1d(t, coords, axis=0, kind="linear", fill_value="extrapolate", bounds_error=False)
    return f(t)


def filter_static_segment_events(
    coords: np.ndarray,
    frame_indices: np.ndarray,
    threshold_px: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove ETAP events between frame pairs with displacement <= threshold.
    Keeps all frames, only removes intermediate events in static segments.
    
    Returns: (filtered_coords, filtered_frame_indices)
    """
    # Cannot return filtered frames if only frames
    if len(frame_indices) < 2:
        return coords.copy(), frame_indices.copy()
    
    
    frame_indices = np.asarray(frame_indices, dtype=int)
    N = len(coords)
    # Init keep all frames
    keep_mask = np.ones(N, dtype=bool)
    
    # Check each frame pair
    for i in range(len(frame_indices) - 1):
        idx_start = frame_indices[i]
        idx_end = frame_indices[i + 1]
        
        displacement = np.linalg.norm(coords[idx_end] - coords[idx_start])
        
        # If static segment, remove intermediate events
        if displacement <= threshold_px and idx_end > idx_start + 1:
            keep_mask[idx_start + 1:idx_end] = False
    
    filtered_coords = coords[keep_mask]
    old_to_new = np.cumsum(keep_mask) - 1
    filtered_frame_indices = old_to_new[frame_indices]
    
    return filtered_coords, filtered_frame_indices


def filter_low_motion_frames(
    coords: np.ndarray,
    frame_indices: np.ndarray,
    threshold_px: float,
    preserve_first_last: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove entire frames (and their events) when frame-to-frame motion <= threshold.
    More aggressive than filter_static_segment_events.
    
    Returns: (filtered_coords, filtered_frame_indices)
    """
    if len(frame_indices) < 2:
        return coords.copy(), frame_indices.copy()
    
    frame_indices = np.asarray(frame_indices, dtype=int)
    
    # Compute frame-to-frame displacements
    frame_coords = coords[frame_indices]
    displacements = np.linalg.norm(np.diff(frame_coords, axis=0), axis=1)
    
    # Determine which frames to keep
    keep_frame_mask = np.ones(len(frame_indices), dtype=bool)
    for i in range(1, len(frame_indices)):
        if displacements[i - 1] <= threshold_px:
            keep_frame_mask[i] = False
    
    # Always keep first and last if requested
    if preserve_first_last and len(keep_frame_mask) >= 2:
        keep_frame_mask[0] = True
        keep_frame_mask[-1] = True
    
    kept_frame_indices = frame_indices[keep_frame_mask]
    
    # Build coordinate mask
    N = len(coords)
    keep_coord_mask = np.zeros(N, dtype=bool)
    
    for i, kept_idx in enumerate(kept_frame_indices):
        if i == 0:
            keep_coord_mask[:kept_idx + 1] = True
        else:
            prev_kept_idx = kept_frame_indices[i - 1]
            keep_coord_mask[prev_kept_idx + 1:kept_idx + 1] = True
    
    filtered_coords = coords[keep_coord_mask]
    old_to_new = np.cumsum(keep_coord_mask) - 1
    filtered_frame_indices = old_to_new[kept_frame_indices]
    
    return filtered_coords, filtered_frame_indices


def load_landmark_tracks(in_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load landmark tracking data from directory of npz files.
    
    Returns:
        all_coords: (num_frames, points_per_frame, num_landmarks, 2)
        frame_indices: Indices marking frame boundaries in flattened coords
    """
    in_dir = Path(in_dir)
    npz_files = sorted(in_dir.glob("ETAP_track_*.npz"))

    if not npz_files:
        raise FileNotFoundError(f"No ETAP_track_*.npz files found in {in_dir}")
    
    # Load first to get dimensions
    first = np.load(npz_files[0])
    coords0 = first["coords"]  # shape (1, points_per_frame, num_landmarks, 2)
    _, points_per_frame, num_landmarks, _ = coords0.shape
    
    # Load all files
    all_segments = []
    for path in npz_files:
        data = np.load(path)
        coords = data["coords"][0]  # Remove first dim: (points_per_frame, num_landmarks, 2)
        all_segments.append(coords)
    
    # Stack: (num_frames, points_per_frame, num_landmarks, 2)
    all_coords = np.stack(all_segments)
    num_frames = all_coords.shape[0]
    
    # Frame indices in flattened coordinate array
    # When we flatten per landmark, each frame starts at multiples of points_per_frame
    frame_indices = np.arange(0, num_frames * points_per_frame, points_per_frame)
    
    return all_coords, frame_indices


def main():
    in_dir = Path("/home/samuel/data/fast_move/landmark_per_frame")
    out_dir = Path("/home/samuel/EFT/scrap")
    out_dir.mkdir(exist_ok=True, parents=True)
    
    # Parameter sweep ranges
    
    smoothing_range = [10.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
    degree = 3
    
    # Load data once
    all_coords, frame_indices = load_landmark_tracks(in_dir)
    print(f"Loaded coords shape: {all_coords.shape}")
    num_frames, points_per_frame, num_landmarks, _ = all_coords.shape
    
    # Target only landmark 13
    target_landmark = 13
    print(f"\nRunning fitting for Landmark {target_landmark} only")
    
    out_path = out_dir / f"landmark_{target_landmark}_fitting_results.npz"
    
    results = {}
    
    coords_full = all_coords[:, :, target_landmark, :].reshape(-1, 2)
    n_total = len(coords_full)
    
    results['coords_full'] = coords_full
    # Raw data smoothing
    print("Processing raw data smoothing...")
    for s in smoothing_range:
        try:
            smooth_coords, _ = fit_bspline(
                coords_full, degree=degree, smoothing=s, n_eval=n_total
            )
            results[f"raw_bspline_s{s}"] = smooth_coords
        except Exception as e:
            print(f"Failed to fit spline for raw s={s}: {e}")

    np.savez(
        out_path,
        **results,
        smoothing_range=smoothing_range,
        target_landmark=target_landmark
    )
    
    print(f"\n✓ Saved: {out_path.name}")
    print(f"Results saved to: {out_dir}")

if __name__ == '__main__':
    main()
