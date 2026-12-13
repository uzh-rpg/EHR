"""
3D mesh metrics with Procrustes alignment.

Provides translation-invariant vertex error metrics for comparing
FLAME mesh reconstructions.
"""

import numpy as np
from typing import Optional, Dict
from scipy.spatial import cKDTree

from ..alignment.procrustes import procrustes_align, rigid_align


# FLAME face region vertex indices
# These are approximate regions based on FLAME mesh topology
FLAME_REGIONS = {
    'face': list(range(0, 2800)),      # Main face region (excluding ears, back of head)
    'eyes': list(range(2800, 3200)),   # Eye region
    'mouth': list(range(2930, 3050)),  # Mouth/lips region
    'nose': list(range(1700, 1900)),   # Nose region
    'forehead': list(range(200, 500)), # Forehead region
    'jaw': list(range(3000, 3500)),    # Jaw/chin region
}


def aligned_vertex_rmse(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    allow_scale: bool = True,
    vertex_indices: Optional[np.ndarray] = None,
) -> float:
    """
    Compute RMSE between two meshes after Procrustes alignment.
    """
    # Subset vertices if indices provided
    if vertex_indices is not None:
        verts_a = verts_a[vertex_indices]
        verts_b = verts_b[vertex_indices]

    # Align verts_a to verts_b
    verts_a_aligned, _ = procrustes_align(verts_a, verts_b, allow_scale=allow_scale)

    # Compute RMSE
    diff = verts_a_aligned - verts_b
    mse = np.mean(np.sum(diff ** 2, axis=1))
    rmse = np.sqrt(mse)

    return rmse


def aligned_vertex_mae(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    allow_scale: bool = True,
    vertex_indices: Optional[np.ndarray] = None,
) -> float:
    """
    Compute MAE (Mean Absolute Error) between two meshes after Procrustes alignment.
    """
    if vertex_indices is not None:
        verts_a = verts_a[vertex_indices]
        verts_b = verts_b[vertex_indices]

    verts_a_aligned, _ = procrustes_align(verts_a, verts_b, allow_scale=allow_scale)

    diff = verts_a_aligned - verts_b
    distances = np.sqrt(np.sum(diff ** 2, axis=1))
    mae = np.mean(distances)

    return mae


def per_region_error(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    region: str = 'face',
    allow_scale: bool = True,
    align_on_full: bool = True,
) -> float:
    """
    Compute error for a specific face region.
    """
    if region not in FLAME_REGIONS:
        raise ValueError(f"Unknown region: {region}. Available: {list(FLAME_REGIONS.keys())}")

    region_indices = np.array(FLAME_REGIONS[region])

    if align_on_full:
        # Align on full mesh
        verts_a_aligned, _ = procrustes_align(verts_a, verts_b, allow_scale=allow_scale)
        # Compute error on region only
        diff = verts_a_aligned[region_indices] - verts_b[region_indices]
    else:
        # Align and compute on region only
        verts_a_aligned, _ = procrustes_align(
            verts_a[region_indices], verts_b[region_indices], allow_scale=allow_scale
        )
        diff = verts_a_aligned - verts_b[region_indices]

    mse = np.mean(np.sum(diff ** 2, axis=1))
    rmse = np.sqrt(mse)

    return rmse


def per_vertex_error(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    allow_scale: bool = True,
) -> np.ndarray:
    """
    Compute per-vertex Euclidean distance after alignment.
    """
    verts_a_aligned, _ = procrustes_align(verts_a, verts_b, allow_scale=allow_scale)
    diff = verts_a_aligned - verts_b
    distances = np.sqrt(np.sum(diff ** 2, axis=1))
    return distances


def chamfer_distance(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    allow_scale: bool = True,
) -> float:
    """
    Compute Chamfer distance between two meshes after alignment.

    Chamfer distance is the mean of closest-point distances in both directions.
    Useful when meshes may have different topology.

    Args:
        verts_a: First mesh vertices, shape (N, 3)
        verts_b: Second mesh vertices, shape (M, 3)
        allow_scale: If True, align before computing distance

    Returns:
        Chamfer distance
    """
    if allow_scale:
        verts_a_aligned, _ = procrustes_align(verts_a, verts_b, allow_scale=True)
    else:
        verts_a_aligned = verts_a

    # Build KD-trees
    tree_a = cKDTree(verts_a_aligned)
    tree_b = cKDTree(verts_b)

    # Distances from A to B
    dist_a_to_b, _ = tree_b.query(verts_a_aligned)
    # Distances from B to A
    dist_b_to_a, _ = tree_a.query(verts_b)

    chamfer = (np.mean(dist_a_to_b) + np.mean(dist_b_to_a)) / 2

    return chamfer



def compute_all_mesh_metrics(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    allow_scale: bool = True,
) -> Dict[str, float]:
    """
    Compute all mesh metrics at once.

    Args:
        verts_a: First mesh vertices, shape (N, 3)
        verts_b: Second mesh vertices, shape (N, 3)
        allow_scale: If True, allow scale in alignment

    Returns:
        Dict with all metrics
    """
    # Align once
    verts_a_aligned, _ = procrustes_align(verts_a, verts_b, allow_scale=allow_scale)

    # Per-vertex distances
    diff = verts_a_aligned - verts_b
    distances = np.sqrt(np.sum(diff ** 2, axis=1))

    metrics = {
        'vertex_rmse': np.sqrt(np.mean(distances ** 2)),
        'vertex_mae': np.mean(distances),
        'vertex_max': np.max(distances),
        'vertex_median': np.median(distances),
        'vertex_std': np.std(distances),
    }

    # Per-region metrics
    for region_name, region_indices in FLAME_REGIONS.items():
        if max(region_indices) < len(distances):
            region_distances = distances[region_indices]
            metrics[f'{region_name}_rmse'] = np.sqrt(np.mean(region_distances ** 2))

    return metrics
