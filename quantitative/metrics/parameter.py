"""
FLAME parameter-space distance metrics.

Computes distances directly in parameter space (expression coefficients,
pose angles, etc.) without requiring mesh reconstruction.
"""

import numpy as np
from typing import Dict, Optional
from scipy.spatial.transform import Rotation


def expression_distance(
    exp_a: np.ndarray,
    exp_b: np.ndarray,
    n_components: Optional[int] = None,
) -> float:
    """
    Compute L2 distance in FLAME expression space.

    Args:
        exp_a: First expression coefficients, shape (1, 100) or (100,)
        exp_b: Second expression coefficients, shape (1, 100) or (100,)
        n_components: If specified, only use first N components

    Returns:
        L2 distance between expression vectors
    """
    exp_a = exp_a.flatten()
    exp_b = exp_b.flatten()

    if n_components is not None:
        exp_a = exp_a[:n_components]
        exp_b = exp_b[:n_components]

    return np.linalg.norm(exp_a - exp_b)


def expression_cosine_similarity(
    exp_a: np.ndarray,
    exp_b: np.ndarray,
    n_components: Optional[int] = None,
) -> float:
    """
    Compute cosine similarity in expression space.

    Args:
        exp_a: First expression coefficients
        exp_b: Second expression coefficients
        n_components: If specified, only use first N components

    Returns:
        Cosine similarity (1 = identical, 0 = orthogonal, -1 = opposite)
    """
    exp_a = exp_a.flatten()
    exp_b = exp_b.flatten()

    if n_components is not None:
        exp_a = exp_a[:n_components]
        exp_b = exp_b[:n_components]

    norm_a = np.linalg.norm(exp_a)
    norm_b = np.linalg.norm(exp_b)

    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0

    return np.dot(exp_a, exp_b) / (norm_a * norm_b)


def pose_geodesic_distance(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
) -> float:
    """
    Compute geodesic (angular) distance between rotation vectors.

    The geodesic distance is the angle of the rotation that would
    transform one orientation to the other.

    Args:
        pose_a: First rotation as axis-angle, shape (1, 3) or (3,)
        pose_b: Second rotation as axis-angle, shape (1, 3) or (3,)

    Returns:
        Geodesic distance in radians
    """
    pose_a = pose_a.flatten()
    pose_b = pose_b.flatten()

    # Convert axis-angle to rotation matrices
    R_a = Rotation.from_rotvec(pose_a)
    R_b = Rotation.from_rotvec(pose_b)

    # Compute relative rotation
    R_rel = R_a.inv() * R_b

    # Get angle of relative rotation
    angle = R_rel.magnitude()

    return angle


def pose_geodesic_distance_degrees(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
) -> float:
    """
    Compute geodesic distance in degrees.

    Args:
        pose_a: First rotation as axis-angle
        pose_b: Second rotation as axis-angle

    Returns:
        Geodesic distance in degrees
    """
    return np.degrees(pose_geodesic_distance(pose_a, pose_b))


def jaw_distance(
    jaw_a: np.ndarray,
    jaw_b: np.ndarray,
) -> float:
    """
    Compute distance between jaw poses.

    FLAME jaw is represented as axis-angle rotation (3D).
    The primary component is typically the x-axis (jaw opening).

    Args:
        jaw_a: First jaw pose, shape (1, 3) or (3,)
        jaw_b: Second jaw pose, shape (1, 3) or (3,)

    Returns:
        L2 distance between jaw parameters
    """
    jaw_a = jaw_a.flatten()
    jaw_b = jaw_b.flatten()
    return np.linalg.norm(jaw_a - jaw_b)


def shape_distance(
    shape_a: np.ndarray,
    shape_b: np.ndarray,
    n_components: Optional[int] = None,
) -> float:
    """
    Compute L2 distance in FLAME shape space.

    Args:
        shape_a: First shape coefficients, shape (1, 300) or (300,)
        shape_b: Second shape coefficients, shape (1, 300) or (300,)
        n_components: If specified, only use first N components

    Returns:
        L2 distance between shape vectors
    """
    shape_a = shape_a.flatten()
    shape_b = shape_b.flatten()

    if n_components is not None:
        shape_a = shape_a[:n_components]
        shape_b = shape_b[:n_components]

    return np.linalg.norm(shape_a - shape_b)


def compute_all_parameter_metrics(
    params_a,
    params_b,
) -> Dict[str, float]:
    """
    Compute all parameter-space metrics.

    Args:
        params_a: FLAMEParams from loader
        params_b: FLAMEParams from loader

    Returns:
        Dict with all parameter metrics
    """
    metrics = {
        # Expression metrics
        'exp_l2': expression_distance(params_a.exp, params_b.exp),
        'exp_l2_top10': expression_distance(params_a.exp, params_b.exp, n_components=10),
        'exp_l2_top5': expression_distance(params_a.exp, params_b.exp, n_components=5),
        'exp_cosine': expression_cosine_similarity(params_a.exp, params_b.exp),

        # Pose metrics
        'head_pose_geodesic_rad': pose_geodesic_distance(params_a.head_pose, params_b.head_pose),
        'head_pose_geodesic_deg': pose_geodesic_distance_degrees(params_a.head_pose, params_b.head_pose),

        # Jaw metrics
        'jaw_l2': jaw_distance(params_a.jaw_pose, params_b.jaw_pose),
        'jaw_geodesic_deg': pose_geodesic_distance_degrees(params_a.jaw_pose, params_b.jaw_pose),

        # Shape metrics
        'shape_l2': shape_distance(params_a.shape, params_b.shape),
        'shape_l2_top50': shape_distance(params_a.shape, params_b.shape, n_components=50),
    }

    return metrics
