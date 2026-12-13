"""
Main comparison API for mesh evaluation.

Provides high-level functions for comparing EFT results against baselines.
"""

import os
import re
import glob
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .loaders.npz_loader import FLAMELoader, FLAMEParams
from .metrics.mesh_3d import aligned_vertex_rmse, per_region_error, compute_all_mesh_metrics
from .metrics.parameter import compute_all_parameter_metrics, expression_distance, pose_geodesic_distance_degrees
from .alignment.procrustes import procrustes_align


@dataclass
class ComparisonResult:
    """Container for comparison results."""
    frame_idx: int
    vertex_rmse: float
    vertex_mae: float
    exp_l2: float
    head_pose_geodesic_deg: float
    jaw_l2: float
    metrics: Dict[str, float]


class MeshComparator:

    def __init__(
        self,
        config_path: Optional[str] = None,
        device: str = 'cuda:0',
        allow_scale: bool = True,
    ):
        """
        Initialize comparator.

        Args:
            config_path: Path to config.json for FLAME model
            device: Torch device
            allow_scale: Allow scale in Procrustes alignment
        """
        self.loader = FLAMELoader(config_path=config_path, device=device)
        self.allow_scale = allow_scale

    def compare_npz_files(
        self,
        npz_a: str,
        npz_b: str,
        compute_mesh: bool = True,
        compute_params: bool = True,
    ) -> Dict[str, float]:
        """
        Compare two NPZ files across all metrics.

        Args:
            npz_a: Path to first NPZ file
            npz_b: Path to second NPZ file
            compute_mesh: If True, compute mesh-based metrics (requires FLAME forward pass)
            compute_params: If True, compute parameter-space metrics

        Returns:
            Dict with all computed metrics
        """
        # Load parameters
        params_a = self.loader.load_params(npz_a)
        params_b = self.loader.load_params(npz_b)

        metrics = {}

        # Parameter-space metrics (fast, no FLAME needed)
        if compute_params:
            param_metrics = compute_all_parameter_metrics(params_a, params_b)
            metrics.update(param_metrics)

        # Mesh-based metrics (requires FLAME forward pass)
        if compute_mesh:
            verts_a = self.loader.reconstruct_vertices(params_a)
            verts_b = self.loader.reconstruct_vertices(params_b)

            mesh_metrics = compute_all_mesh_metrics(verts_a, verts_b, allow_scale=self.allow_scale)
            metrics.update(mesh_metrics)

        return metrics

    def compare_sequences(
        self,
        dir_a: str,
        dir_b: str,
        pattern_a: str = "frame_*_fit_*.npz",
        pattern_b: Optional[str] = None,
        compute_mesh: bool = True,
        compute_params: bool = True,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Compare two method outputs frame-by-frame.

        Args:
            dir_a: Directory with first method's outputs
            dir_b: Directory with second method's outputs
            pattern_a: Glob pattern for dir_a
            pattern_b: Glob pattern for dir_b (defaults to pattern_a)
            compute_mesh: If True, compute mesh metrics
            compute_params: If True, compute parameter metrics
            verbose: If True, print progress

        Returns:
            DataFrame with per-frame metrics
        """
        if pattern_b is None:
            pattern_b = pattern_a

        # Find all files
        files_a = sorted(glob.glob(os.path.join(dir_a, pattern_a)))
        files_b = sorted(glob.glob(os.path.join(dir_b, pattern_b)))

        if verbose:
            print(f"Found {len(files_a)} files in {dir_a}")
            print(f"Found {len(files_b)} files in {dir_b}")

        # Extract frame indices
        def extract_frame_idx(filepath):
            match = re.search(r'(\d+)', os.path.basename(filepath))
            return int(match.group(1)) if match else None

        idx_to_file_a = {extract_frame_idx(f): f for f in files_a}
        idx_to_file_b = {extract_frame_idx(f): f for f in files_b}

        # Find common frames
        common_indices = sorted(set(idx_to_file_a.keys()) & set(idx_to_file_b.keys()))

        if verbose:
            print(f"Comparing {len(common_indices)} common frames")

        # Compare each frame
        results = []
        for i, frame_idx in enumerate(common_indices):
            if verbose and i % 50 == 0:
                print(f"  Processing frame {frame_idx} ({i+1}/{len(common_indices)})")

            metrics = self.compare_npz_files(
                idx_to_file_a[frame_idx],
                idx_to_file_b[frame_idx],
                compute_mesh=compute_mesh,
                compute_params=compute_params,
            )
            metrics['frame_idx'] = frame_idx
            results.append(metrics)

        df = pd.DataFrame(results)

        # Reorder columns to put frame_idx first
        cols = ['frame_idx'] + [c for c in df.columns if c != 'frame_idx']
        df = df[cols]

        return df

    def compare_to_reference(
        self,
        method_dir: str,
        reference_dir: str,
        pattern_method: str = "frame_*_fit_*.npz",
        pattern_reference: Optional[str] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Compare a method's output to a reference/ground-truth.

        Convenience wrapper for compare_sequences with clearer naming.

        Args:
            method_dir: Directory with method outputs
            reference_dir: Directory with reference outputs
            pattern_method: Glob pattern for method files
            pattern_reference: Glob pattern for reference files

        Returns:
            DataFrame with metrics (positive values = method error relative to reference)
        """
        return self.compare_sequences(
            dir_a=method_dir,
            dir_b=reference_dir,
            pattern_a=pattern_method,
            pattern_b=pattern_reference,
            **kwargs,
        )


def summarize_comparison(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Compute summary statistics from comparison DataFrame.

    Args:
        df: DataFrame from MeshComparator.compare_sequences()

    Returns:
        Dict with mean, std, median, min, max for each metric
    """
    summary = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c != 'frame_idx']

    for col in numeric_cols:
        values = df[col].dropna()
        summary[col] = {
            'mean': values.mean(),
            'std': values.std(),
            'median': values.median(),
            'min': values.min(),
            'max': values.max(),
        }

    return summary


def print_summary(summary: Dict[str, Dict[str, float]], key_metrics: Optional[List[str]] = None):
    """
    Pretty-print comparison summary.

    Args:
        summary: Output from summarize_comparison()
        key_metrics: List of metrics to highlight. If None, shows all.
    """
    if key_metrics is None:
        key_metrics = ['vertex_rmse', 'vertex_mae', 'exp_l2', 'head_pose_geodesic_deg', 'jaw_l2']

    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)

    for metric in key_metrics:
        if metric in summary:
            s = summary[metric]
            print(f"\n{metric}:")
            print(f"  Mean:   {s['mean']:.4f}")
            print(f"  Std:    {s['std']:.4f}")
            print(f"  Median: {s['median']:.4f}")
            print(f"  Range:  [{s['min']:.4f}, {s['max']:.4f}]")

    print("\n" + "=" * 60)
