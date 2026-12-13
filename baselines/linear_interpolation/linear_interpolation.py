"""
linear_interpolation.py

Linear interpolation baseline for landmark tracking.
Instead of using B-splines with event-based filtering like the EFT tracker,
this baseline simply draws straight lines between consecutive frame landmarks.

This provides a comparison baseline to measure how much the spline fitting
with event-based refinement improves tracking accuracy.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional
from scipy.interpolate import interp1d


def get_landmarks_at_time(
    interpolators: List[Optional[interp1d]],
    time: float,
    t_min: float,
    t_max: float
) -> np.ndarray:
    """
    Query linearly-interpolated landmarks at an arbitrary time.
    
    Args:
        interpolators: List of interp1d objects, one per landmark
        time: Time in seconds at which to evaluate landmarks
        t_min: Minimum time (start of sequence)
        t_max: Maximum time (end of sequence)
        
    Returns:
        landmarks: Array of shape (num_landmarks, 2) with (x, y) pixel coordinates
    """
    num_landmarks = len(interpolators)
    landmarks = np.zeros((num_landmarks, 2), dtype=np.float32)
    
    # Clamp time to valid range
    time = max(t_min, min(t_max, time))
    
    for lid, interp in enumerate(interpolators):
        if interp is not None:
            landmarks[lid] = interp(time)
    
    return landmarks


def fit_linear_interpolation_to_all_landmarks(
    all_coords: np.ndarray,
    frame_times: Optional[np.ndarray] = None,
    return_per_frame: bool = True,
    n_eval: Optional[int] = None
) -> Tuple[np.ndarray, List[Optional[interp1d]], float, float]:
    """
    Fit linear interpolation to all landmarks in the input array.
    
    This is the baseline equivalent of fit_splines_to_all_landmarks from spline_fit.py.
    Instead of fitting smooth B-splines with event filtering, we simply connect
    consecutive frame landmarks with straight lines.
    
    Args:
        all_coords: (num_frames, points_per_frame, num_landmarks, 2) OR (num_frames, num_landmarks, 2)
                    If points_per_frame > 1, only the FIRST point of each frame is used
                    (the mediapipe detection at frame time).
        frame_times: Optional array of frame times. If None, uses frame indices.
        return_per_frame: If True, evaluates interpolation at exactly 1 point per frame.
        n_eval: Number of evaluation points. Defaults to num_frames if return_per_frame=True.
                           
    Returns:
        interpolated_landmarks: (n_eval, num_landmarks, 2) array of interpolated positions
        interpolators: List of interp1d objects for querying at arbitrary times
        t_min: Minimum time value
        t_max: Maximum time value
    """
    # Handle input shape
    if all_coords.ndim == 3:
        # (T, L, 2) -> (T, 1, L, 2)
        all_coords = all_coords[:, np.newaxis, :, :]
        
    num_frames, points_per_frame, num_landmarks, _ = all_coords.shape
    
    # Use only the first point per frame (the original mediapipe detection)
    # This ignores any ETAP refinement points
    frame_landmarks = all_coords[:, 0, :, :]  # (num_frames, num_landmarks, 2)
    
    # Set up time values
    if frame_times is None:
        frame_times = np.arange(num_frames, dtype=np.float64)
    
    t_min = float(frame_times[0])
    t_max = float(frame_times[-1])
    
    # Determine evaluation points
    if n_eval is None:
        n_eval = num_frames if return_per_frame else num_frames
    
    eval_times = np.linspace(t_min, t_max, n_eval)
    
    # Output containers
    interpolated_output = np.zeros((n_eval, num_landmarks, 2), dtype=np.float32)
    interpolators = []
    
    for lid in range(num_landmarks):
        # Get coordinates for this landmark at each frame
        coords = frame_landmarks[:, lid, :]  # (num_frames, 2)
        
        # Check for NaN values and handle them
        nan_mask = np.isnan(coords[:, 0]) | np.isnan(coords[:, 1])
        if nan_mask.all():
            # All NaN - can't interpolate
            interpolators.append(None)
            continue
        
        if nan_mask.any():
            # Some NaN - fill them before interpolating
            valid_idx = np.where(~nan_mask)[0]
            for dim in range(2):
                coords[nan_mask, dim] = np.interp(
                    np.where(nan_mask)[0],
                    valid_idx,
                    coords[valid_idx, dim]
                )
        
        # Create linear interpolator
        try:
            interp = interp1d(
                frame_times, 
                coords, 
                axis=0, 
                kind='linear',
                bounds_error=False,
                fill_value=(coords[0], coords[-1])  # Extend with edge values
            )
            interpolators.append(interp)
            
            # Evaluate at requested times
            interpolated_output[:, lid, :] = interp(eval_times)
            
        except Exception as e:
            print(f"Warning: Failed to create interpolator for landmark {lid}: {e}")
            interpolators.append(None)
            # Fallback: just use nearest frame values
            for i, t in enumerate(eval_times):
                idx = int(np.clip(np.round((t - t_min) / (t_max - t_min) * (num_frames - 1)), 0, num_frames - 1))
                interpolated_output[i, lid, :] = frame_landmarks[idx, lid, :]
    
    return interpolated_output, interpolators, t_min, t_max


def fit_linear_from_dictionary(
    landmarks_dict: Dict[int, np.ndarray],
    return_per_frame: bool = True,
    n_eval: Optional[int] = None
) -> Tuple[np.ndarray, List[Optional[interp1d]], float, float]:
    """
    Fit linear interpolation to landmarks provided in a dictionary {frame_idx: landmarks}.
    
    This is the linear baseline equivalent of fit_splines_from_dictionary.
    
    Args:
        landmarks_dict: Dictionary mapping frame index (int) to landmarks (L, 2) or (P, L, 2).
        return_per_frame: If True, evaluates at exactly 1 point per frame.
        n_eval: Number of evaluation points.
        
    Returns:
        interpolated_landmarks: (n_eval, num_landmarks, 2) array
        interpolators: List of interp1d objects
        t_min: Minimum time value
        t_max: Maximum time value
    """
    if not landmarks_dict:
        return np.zeros((0, 0, 2)), [], 0.0, 0.0
        
    frames = sorted(landmarks_dict.keys())
    min_f, max_f = frames[0], frames[-1]
    num_frames = max_f - min_f + 1
    
    # Peek at shape
    first_lmk = landmarks_dict[frames[0]]
    if first_lmk.ndim == 2:
        num_landmarks = first_lmk.shape[0]
    else:
        num_landmarks = first_lmk.shape[1]
    
    # Build dense array, only using first point per frame
    frame_landmarks = np.full((num_frames, num_landmarks, 2), np.nan, dtype=np.float32)
    frame_times = np.arange(min_f, max_f + 1, dtype=np.float64)
    
    for f_idx, lmks in landmarks_dict.items():
        rel_idx = f_idx - min_f
        if lmks.ndim == 2:
            frame_landmarks[rel_idx] = lmks
        else:
            # Multiple points per frame - take only the first (mediapipe detection)
            frame_landmarks[rel_idx] = lmks[0]
    
    # Convert to 4D format expected by main function
    all_coords = frame_landmarks[:, np.newaxis, :, :]  # (T, 1, L, 2)
    
    return fit_linear_interpolation_to_all_landmarks(
        all_coords,
        frame_times=frame_times,
        return_per_frame=return_per_frame,
        n_eval=n_eval
    )


def load_landmark_tracks(in_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load landmark tracking data from directory of npz files.
    
    Returns:
        all_coords: (num_frames, points_per_frame, num_landmarks, 2)
        frame_indices: Array of frame timestamps/indices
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
    
    # Frame indices
    frame_indices = np.arange(num_frames, dtype=np.float64)
    
    return all_coords, frame_indices


def compare_with_spline(
    linear_output: np.ndarray,
    spline_output: np.ndarray,
    ground_truth: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compare linear interpolation output with spline fitting output.
    
    Args:
        linear_output: (T, L, 2) linear interpolation result
        spline_output: (T, L, 2) spline fitting result
        ground_truth: Optional (T, L, 2) ground truth landmarks
        
    Returns:
        Dictionary with comparison metrics
    """
    metrics = {}
    
    # Difference between methods
    diff = np.linalg.norm(linear_output - spline_output, axis=-1)  # (T, L)
    metrics['mean_diff_px'] = float(np.mean(diff))
    metrics['max_diff_px'] = float(np.max(diff))
    metrics['std_diff_px'] = float(np.std(diff))
    
    # Per-landmark mean difference
    metrics['per_landmark_mean_diff'] = diff.mean(axis=0).tolist()
    
    if ground_truth is not None:
        # Compare both to ground truth
        linear_err = np.linalg.norm(linear_output - ground_truth, axis=-1)
        spline_err = np.linalg.norm(spline_output - ground_truth, axis=-1)
        
        metrics['linear_mean_err_px'] = float(np.mean(linear_err))
        metrics['spline_mean_err_px'] = float(np.mean(spline_err))
        metrics['improvement_px'] = metrics['linear_mean_err_px'] - metrics['spline_mean_err_px']
        metrics['improvement_percent'] = (
            (metrics['linear_mean_err_px'] - metrics['spline_mean_err_px']) 
            / metrics['linear_mean_err_px'] * 100
            if metrics['linear_mean_err_px'] > 0 else 0.0
        )
    
    return metrics


def main():
    """Demo usage of linear interpolation baseline."""
    in_dir = Path("/home/samuel/data/fast_move/landmark_per_frame")
    out_dir = Path("/home/samuel/EFT/scrap")
    out_dir.mkdir(exist_ok=True, parents=True)
    
    if not in_dir.exists():
        print(f"Directory not found: {in_dir}")
        return
    
    print(f"Loading tracks from {in_dir}...")
    all_coords, frame_times = load_landmark_tracks(in_dir)
    print(f"Loaded coords shape: {all_coords.shape}")
    num_frames, points_per_frame, num_landmarks, _ = all_coords.shape
    
    print(f"\nFitting linear interpolation...")
    linear_output, interpolators, t_min, t_max = fit_linear_interpolation_to_all_landmarks(
        all_coords, frame_times
    )
    
    print(f"Result shape: {linear_output.shape}")
    print(f"Time range: [{t_min}, {t_max}]")
    
    # Save result
    out_path = out_dir / "linear_interpolation_baseline.npy"
    np.save(out_path, linear_output)
    print(f"Saved to {out_path}")
    
    # Try to load spline result for comparison
    spline_path = out_dir / "final_splines_refactored.npy"
    if spline_path.exists():
        spline_output = np.load(spline_path)
        if spline_output.shape == linear_output.shape:
            print("\nComparing with spline fitting...")
            metrics = compare_with_spline(linear_output, spline_output)
            for key, val in metrics.items():
                if isinstance(val, list):
                    print(f"  {key}: [array of {len(val)} values]")
                else:
                    print(f"  {key}: {val:.4f}")


if __name__ == "__main__":
    main()
