"""
Procrustes and rigid alignment for 3D meshes.
The Greek iron bed guy
"""

import numpy as np
from typing import Tuple, Optional


def procrustes_align(
    source: np.ndarray,
    target: np.ndarray,
    allow_scale: bool = True,
    return_transform: bool = False
) -> Tuple[np.ndarray, Optional[dict]]:
    """
    Align source vertices to target using Procrustes analysis.

    Uses SVD to find the optimal rotation (and optionally scale) that
    minimizes the sum of squared distances between corresponding vertices.

    Args:
        source: Source vertices, shape (N, 3)
        target: Target vertices, shape (N, 3)
        allow_scale: If True, also optimize for scale (similarity transform).
                    If False, only rotation + translation (rigid transform).
        return_transform: If True, return transform parameters

    Returns:
        aligned: Aligned source vertices, shape (N, 3)
        transform: Dict with 'R', 's', 't_source', 't_target' if return_transform=True
    """
    assert source.shape == target.shape, f"Shape mismatch: {source.shape} vs {target.shape}"
    assert source.shape[1] == 3, f"Expected 3D vertices, got shape {source.shape}"

    # Center both point clouds
    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)

    source_centered = source - source_centroid
    target_centered = target - target_centroid

    # Compute optimal rotation using SVD
    # We want to find R that minimizes ||target_centered - s * source_centered @ R.T||^2
    # has closed form solution its the svd
    H = source_centered.T @ target_centered  # (3, 3)
    U, S, Vt = np.linalg.svd(H)

    # Handle reflection case
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Compute scale if allowed
    if allow_scale:
        # Scale that minimizes ||target_centered - s * source_centered @ R.T||^2
        source_rotated = source_centered @ R.T
        scale = np.sum(target_centered * source_rotated) / (np.sum(source_rotated ** 2) + 1e-8)
    else:
        scale = 1.0

    # Apply transformation: aligned = scale * (source - source_centroid) @ R.T + target_centroid
    aligned = scale * source_centered @ R.T + target_centroid

    if return_transform:
        transform = {
            'R': R,
            's': scale,
            't_source': source_centroid,
            't_target': target_centroid,
        }
        return aligned, transform

    return aligned, None


def rigid_align(
    source: np.ndarray,
    target: np.ndarray,
    return_transform: bool = False
) -> Tuple[np.ndarray, Optional[dict]]:
    return procrustes_align(source, target, allow_scale=False, return_transform=return_transform)


def apply_transform(
    vertices: np.ndarray,
    transform: dict,
) -> np.ndarray:
    """
    Apply a previously computed Procrustes transform to new vertices.

    Args:
        vertices: Vertices to transform, shape (N, 3)
        transform: Transform dict from procrustes_align with return_transform=True

    Returns:
        transformed: Transformed vertices, shape (N, 3)
    """
    R = transform['R']
    s = transform['s']
    t_source = transform['t_source']
    t_target = transform['t_target']

    centered = vertices - t_source
    transformed = s * centered @ R.T + t_target

    return transformed
