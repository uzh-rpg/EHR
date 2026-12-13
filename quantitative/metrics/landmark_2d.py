"""
2D landmark metrics.

Computes Normalized Mean Error (NME) and other 2D landmark metrics.
"""

import numpy as np
from typing import Optional, Tuple


def landmark_nme(
    lmks_a: np.ndarray,
    lmks_b: np.ndarray,
    normalization: str = 'interocular',
    interocular_indices: Optional[Tuple[int, int]] = None,
) -> float:
    """
    Compute Normalized Mean Error (NME) between 2D landmarks.

    NME is the mean Euclidean distance normalized by a reference distance
    (typically inter-ocular distance).

    Args:
        lmks_a: First landmarks, shape (N, 2) or (1, N, 2)
        lmks_b: Second landmarks, shape (N, 2) or (1, N, 2)
        normalization: 'interocular' (distance between eye centers),
                      'bbox' (bounding box diagonal),
                      'none' (raw pixel distance)
        interocular_indices: Tuple of (left_eye_idx, right_eye_idx) for 68 landmarks.
                            Default is (36, 45) for 68-point landmarks.

    Returns:
        NME value (lower is better, typically in range 0-0.1 for good fits)
    """
    lmks_a = np.squeeze(lmks_a)  # (N, 2)
    lmks_b = np.squeeze(lmks_b)

    assert lmks_a.shape == lmks_b.shape, f"Shape mismatch: {lmks_a.shape} vs {lmks_b.shape}"

    # Compute per-landmark Euclidean distances
    diff = lmks_a - lmks_b
    distances = np.sqrt(np.sum(diff ** 2, axis=1))  # (N,)
    mean_distance = np.mean(distances)

    # Normalize
    if normalization == 'interocular':
        if interocular_indices is None:
            # Default for 68-point landmarks
            # Left eye outer corner (36), right eye outer corner (45)
            if lmks_b.shape[0] >= 68:
                interocular_indices = (36, 45)
            else:
                # Fallback to bbox
                normalization = 'bbox'

        if normalization == 'interocular':
            left_eye = lmks_b[interocular_indices[0]]
            right_eye = lmks_b[interocular_indices[1]]
            interocular_dist = np.linalg.norm(left_eye - right_eye)
            if interocular_dist < 1e-6:
                interocular_dist = 1.0
            nme = mean_distance / interocular_dist
            return nme

    if normalization == 'bbox':
        # Use bounding box diagonal
        bbox_min = np.min(lmks_b, axis=0)
        bbox_max = np.max(lmks_b, axis=0)
        bbox_diag = np.linalg.norm(bbox_max - bbox_min)
        if bbox_diag < 1e-6:
            bbox_diag = 1.0
        nme = mean_distance / bbox_diag
        return nme

    # No normalization
    return mean_distance


def landmark_mae(
    lmks_a: np.ndarray,
    lmks_b: np.ndarray,
) -> float:
    """
    Compute Mean Absolute Error between landmarks (no normalization).

    Args:
        lmks_a: First landmarks, shape (N, 2)
        lmks_b: Second landmarks, shape (N, 2)

    Returns:
        MAE in pixels
    """
    lmks_a = np.squeeze(lmks_a)
    lmks_b = np.squeeze(lmks_b)

    diff = lmks_a - lmks_b
    distances = np.sqrt(np.sum(diff ** 2, axis=1))

    return np.mean(distances)


def landmark_rmse(
    lmks_a: np.ndarray,
    lmks_b: np.ndarray,
) -> float:
    """
    Compute Root Mean Square Error between landmarks.

    Args:
        lmks_a: First landmarks, shape (N, 2)
        lmks_b: Second landmarks, shape (N, 2)

    Returns:
        RMSE in pixels
    """
    lmks_a = np.squeeze(lmks_a)
    lmks_b = np.squeeze(lmks_b)

    diff = lmks_a - lmks_b
    squared_distances = np.sum(diff ** 2, axis=1)

    return np.sqrt(np.mean(squared_distances))


def per_landmark_error(
    lmks_a: np.ndarray,
    lmks_b: np.ndarray,
) -> np.ndarray:
    """
    Compute per-landmark Euclidean distance.

    Args:
        lmks_a: First landmarks, shape (N, 2)
        lmks_b: Second landmarks, shape (N, 2)

    Returns:
        Per-landmark distances, shape (N,)
    """
    lmks_a = np.squeeze(lmks_a)
    lmks_b = np.squeeze(lmks_b)

    diff = lmks_a - lmks_b
    distances = np.sqrt(np.sum(diff ** 2, axis=1))

    return distances
