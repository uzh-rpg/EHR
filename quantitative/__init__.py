"""
Quantitative comparison module for EFT mesh evaluation.

Compares EFT mesh results against baselines (DECA, linear interpolation, etc.)
using translation-invariant 3D vertex metrics via Procrustes alignment.
"""

from .compare import MeshComparator
from .loaders.npz_loader import FLAMELoader
from .alignment.procrustes import procrustes_align
from .metrics.mesh_3d import aligned_vertex_rmse, per_region_error
from .metrics.parameter import expression_distance, pose_geodesic_distance

__all__ = [
    'MeshComparator',
    'FLAMELoader',
    'procrustes_align',
    'aligned_vertex_rmse',
    'per_region_error',
    'expression_distance',
    'pose_geodesic_distance',
]
