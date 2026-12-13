import numpy as np
from pathlib import Path
from tqdm import tqdm
from scipy.interpolate import splev
from spline.spline_utils import load_landmark_tracks, filter_static_segment_events, filter_low_motion_frames, fit_bspline
from typing import Dict, List, Tuple, Union


def get_mediapipe_landmarks(
    tck_list: List[object],
    time: float,
    t_min: float,
    t_max: float
) -> np.ndarray:
    """
    Query spline-interpolated landmarks at an arbitrary time.
    
    Args:
        tck_list: List of tck tuples from fit_splines_with_interpolator, one per landmark
        time: Time in seconds at which to evaluate landmarks
        t_min: Minimum time (start of sequence)
        t_max: Maximum time (end of sequence)
        
    Returns:
        landmarks: Array of shape (num_landmarks, 2) with (x, y) pixel coordinates
    """
    num_landmarks = len(tck_list)
    landmarks = np.zeros((num_landmarks, 2), dtype=np.float32)
    
    # Convert time to normalized u in [0, 1]
    t_range = t_max - t_min
    if t_range <= 0:
        u = 0.0
    else:
        u = (time - t_min) / t_range
        u = max(0.0, min(1.0, u))  # Clamp to valid range
    
    for lid, tck in enumerate(tck_list):
        if tck is not None:
            xy = splev(u, tck)
            landmarks[lid, 0] = xy[0]
            landmarks[lid, 1] = xy[1]
    
    return landmarks


def fit_splines_with_interpolator(
    all_coords: np.ndarray,
    frame_indices: np.ndarray = None,
    degree: int = 3,
    smoothing: float = 500.0,
    event_threshold_px: float = 1.0,
    frame_threshold_px: float = 0.0,
) -> Tuple[np.ndarray, List[object]]:
    """
    Fit B-splines to all landmarks and return both smoothed coords AND tck objects.

    Sub-frame ETAP points (points_per_frame > 1) are aggregated to per-frame
    medians before fitting, so the spline tracks frame-level motion rather
    than intra-frame ETAP noise.

    Args:
        all_coords: (num_frames, points_per_frame, num_landmarks, 2) OR (num_frames, num_landmarks, 2)
        frame_indices: Indices marking frame boundaries (unused with median aggregation).
        degree: Spline degree.
        smoothing: Smoothing factor 's' for splprep.
        event_threshold_px: Unused (kept for backward compatibility).
        frame_threshold_px: Threshold for static frame filtering.

    Returns:
        smoothed_landmarks: (num_frames, num_landmarks, 2) evaluated at frame times
        tck_list: List of tck tuples (one per landmark) for use with get_mediapipe_landmarks
    """
    # Handle input shape
    if all_coords.ndim == 3:
        all_coords = all_coords[:, np.newaxis, :, :]
        
    num_frames, points_per_frame, num_landmarks, _ = all_coords.shape
    
    if frame_indices is None:
        if points_per_frame > 1:
            frame_indices = np.arange(0, num_frames * points_per_frame, points_per_frame)
        else:
            frame_indices = np.arange(num_frames)

    smoothed_output = np.zeros((num_frames, num_landmarks, 2), dtype=np.float32)
    tck_list = []
    
    for lid in tqdm(range(num_landmarks), desc="Fitting Splines"):
        # Aggregate sub-frame ETAP points to per-frame medians.
        # Raw shape per landmark: (num_frames, points_per_frame, 2)
        # Median reduces to (num_frames, 2) — one clean point per frame.
        per_frame = all_coords[:, :, lid, :]  # (num_frames, points_per_frame, 2)
        coords_agg = np.median(per_frame, axis=1)  # (num_frames, 2)

        # Filter static frames if requested
        if frame_threshold_px > 0 and len(coords_agg) > 1:
            agg_indices = np.arange(len(coords_agg))
            coords_final, _ = filter_low_motion_frames(
                coords_agg, agg_indices, threshold_px=frame_threshold_px
            )
        else:
            coords_final = coords_agg

        # Fit spline to the per-frame medians
        try:
            smooth_coords, tck = fit_bspline(
                coords_final, degree=degree, smoothing=smoothing, n_eval=num_frames
            )
            smoothed_output[:, lid, :] = smooth_coords
            tck_list.append(tck)
        except Exception:
            smoothed_output[:, lid, :] = coords_agg[:num_frames]
            tck_list.append(None)

    return smoothed_output, tck_list

def fit_splines_from_dictionary(
    landmarks_dict: Dict[int, np.ndarray],
    degree: int = 3,
    smoothing: float = 500.0,
    event_threshold_px: float = 1.0,
    frame_threshold_px: float = 0.0,
    return_per_frame: bool = True
) -> np.ndarray:
    """
    Fit splines to landmarks provided in a dictionary {frame_idx: landmarks}.
    
    Args:
        landmarks_dict: Dictionary mapping frame index (int) to landmarks (L, 2) or (P, L, 2).
        ... (rest same as fit_splines_to_all_landmarks)
        
    Returns:
        smoothed_landmarks: (num_frames, num_landmarks, 2) array.
                            Frames without data in dict will be interpolated or zeroed?
                            We assume contiguous frames from min(keys) to max(keys).
    """
    if not landmarks_dict:
        return np.zeros((0, 0, 2))
        
    frames = sorted(landmarks_dict.keys())
    min_f, max_f = frames[0], frames[-1]
    num_frames = max_f - min_f + 1
    
    # Peek at shape
    first_lmk = landmarks_dict[frames[0]] # shape (L, 2) or (P, L, 2)
    if first_lmk.ndim == 2:
        # (L, 2) -> (1, L, 2)
        P = 1
        num_landmarks = first_lmk.shape[0]
    else:
        P = first_lmk.shape[0]
        num_landmarks = first_lmk.shape[1]
        
    # Construct flat array for fitting function
    # We need to fill gaps? 
    # For simplicity, we convert dict to array, assuming sorted keys match indices relative to min_f if they are contiguous.
    # If not contiguous, we treat missing frames as empty/filtered?
    # `fit_splines_to_all_landmarks` expects a contiguous array.
    # We will build a dense array, filling gaps with NaNs or last known?
    
    # Better approach: Just construct list of (frame_idx, lmk) and reconstruct.
    # But `fit_splines_to_all_landmarks` takes `all_coords` array.
    
    all_coords_list = []
    frame_indices_list = []
    
    # We need to strictly map frame indices to time.
    # If we pass `frame_indices` to `fit_splines_to_all_landmarks` effectively?
    # Actually `fit_splines_to_all_landmarks` computes `frame_indices` assuming dense input.
    # Let's adapt `fit_splines_to_all_landmarks` to take explicit time/frame indices if we want robust handling.
    # But here, let's just densify the dictionary into an array (num_frames, P, L, 2).
    
    dense_coords = np.zeros((num_frames, P, num_landmarks, 2), dtype=np.float32)
    # Initialize with NaNs to detect gaps?
    dense_coords[:] = np.nan
    
    for f_idx, lmks in landmarks_dict.items():
        rel_idx = f_idx - min_f
        if lmks.ndim == 2:
            dense_coords[rel_idx, 0] = lmks
        else:
            dense_coords[rel_idx] = lmks
            
    # Handle NaNs? Interpolate? 
    # For now, forward fill simple
    mask = np.isnan(dense_coords[:,0,0,0])
    if np.any(mask):
        # Forward fill
        # This is rough, but robust enough for a helper
        # Actually proper interpolation happens in spline fit if we just ignore NaNs?
        # spline_fit utils might choke on NaNs.
        # Let's just linearly interpolate NaNs for now.
        for l in range(num_landmarks):
             # reshape (T*P, 2)
             pts = dense_coords[:, :, l, :].reshape(-1, 2)
             # simple linear interp for each dim
             nans = np.isnan(pts[:,0])
             x = lambda z: z.nonzero()[0]
             pts[nans, 0] = np.interp(x(nans), x(~nans), pts[~nans, 0])
             pts[nans, 1] = np.interp(x(nans), x(~nans), pts[~nans, 1])
             dense_coords[:, :, l, :] = pts.reshape(num_frames, P, 2)

    return fit_splines_to_all_landmarks(
        dense_coords,
        degree=degree, 
        smoothing=smoothing, 
        event_threshold_px=event_threshold_px,
        frame_threshold_px=frame_threshold_px, 
        return_per_frame=return_per_frame
    )

def fit_splines_to_all_landmarks(
    all_coords: np.ndarray,
    frame_indices: np.ndarray = None,
    degree: int = 3,
    smoothing: float = 500.0,
    event_threshold_px: float = 1.0,
    frame_threshold_px: float = 0.0,
    return_per_frame: bool = True
) -> np.ndarray:
    """
    Fit B-splines to all landmarks in the input array.
    
    Args:
        all_coords: (num_frames, points_per_frame, num_landmarks, 2) OR (num_frames, num_landmarks, 2)
        frame_indices: Indices marking frame boundaries in flattened coords. Computed if None.
        degree: Spline degree.
        smoothing: Smoothing factor 's'.
        event_threshold_px: Threshold for micro-motion filtering (intra-frame/segment).
        frame_threshold_px: Threshold for static frame filtering.
        return_per_frame: If True, evaluates spline at exactly 1 point per frame (uniformly).
                          If False, returns 'n_eval' points equal to total input points.
                          
    Returns:
        smoothed_landmarks: (num_frames, num_landmarks, 2) if return_per_frame=True
    """
    
    # Handle input dictionary/array shape
    if all_coords.ndim == 3:
        # (T, L, 2) -> (T, 1, L, 2)
        all_coords = all_coords[:, np.newaxis, :, :]
        
    num_frames, points_per_frame, num_landmarks, _ = all_coords.shape
    
    if frame_indices is None:
        # Assume uniform structure
        if points_per_frame > 1:
             frame_indices = np.arange(0, num_frames * points_per_frame, points_per_frame)
        else:
             frame_indices = np.arange(num_frames)

    # Output container
    # If we want per-frame output, shape is (num_frames, num_landmarks, 2)
    smoothed_output = np.zeros((num_frames, num_landmarks, 2), dtype=np.float32)
    
    for lid in tqdm(range(num_landmarks), desc="Fitting Splines"):
        # Extract coords for this landmark: (T * P, 2)
        coords_full = all_coords[:, :, lid, :].reshape(-1, 2)
        
        # 1. Filter Events
        if event_threshold_px > 0 and points_per_frame > 1:
            coords_filtered, frames_filtered = filter_static_segment_events(
                coords_full, frame_indices, threshold_px=event_threshold_px
            )
        else:
            coords_filtered = coords_full
            frames_filtered = frame_indices

        # 2. Filter Frames
        if frame_threshold_px > 0:
             # This requires logic adapted to potentially filtered stream
             coords_final, _ = filter_low_motion_frames(
                coords_filtered, frames_filtered, threshold_px=frame_threshold_px
            )
        else:
            coords_final = coords_filtered
            
        # 3. Fit Spline
        try:
            n_eval = num_frames if return_per_frame else len(coords_full)
            smooth_coords, _ = fit_bspline(
                coords_final, degree=degree, smoothing=smoothing, n_eval=n_eval
            )
            
            if return_per_frame:
                smoothed_output[:, lid, :] = smooth_coords
            else:
                # If variable length, we can't easily stack into numpy array unless we decided on shape
                # For this function, we enforce fixed shape output (per frame) standard practice
                pass 
                
        except Exception:
            # Fallback to linear or zeros if fit fails (e.g. too few points)
            # For now, just copy stride
            stride = len(coords_full) // num_frames
            smoothed_output[:, lid, :] = coords_full[::stride][:num_frames]

    return smoothed_output

def main():
    in_dir = Path("/home/samuel/data/fast_move/landmark_per_frame")
    if not in_dir.exists():
        print(f"Directory not found: {in_dir}")
        return

    print(f"Loading tracks from {in_dir}...")
    all_coords, frame_indices = load_landmark_tracks(in_dir)
    
    smoothed = fit_splines_to_all_landmarks(
        all_coords, frame_indices, degree=3, smoothing=1000.0, event_threshold_px=3.0
    )
    
    print(f"Result shape: {smoothed.shape}")
    out_path = Path("/home/samuel/EFT/scrap/final_splines_refactored.npy")
    np.save(out_path, smoothed)
    print(f"Saved to {out_path}")

if __name__ == "__main__":
    main()
