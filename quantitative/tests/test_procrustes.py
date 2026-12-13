#!/usr/bin/env python3
"""
Unit tests for Procrustes alignment.

Verifies that:
1. Translation-only difference → RMSE ~0 after alignment
2. Rotation-only difference → RMSE ~0 after alignment
3. Scale difference with allow_scale=True → RMSE ~0
4. Scale difference with allow_scale=False → RMSE > 0
"""

import numpy as np
import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from quantitative.alignment.procrustes import procrustes_align, rigid_align
from quantitative.metrics.mesh_3d import aligned_vertex_rmse


def test_translation_invariance():
    """Test that pure translation results in ~0 RMSE after alignment."""
    np.random.seed(42)

    # Create random mesh
    mesh_a = np.random.randn(1000, 3)

    # Translate by [5, 0, 0]
    mesh_b = mesh_a + np.array([5.0, 0.0, 0.0])

    # Align
    mesh_a_aligned, transform = procrustes_align(mesh_a, mesh_b, return_transform=True)

    # Compute RMSE
    diff = mesh_a_aligned - mesh_b
    rmse = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))

    print(f"Translation test: RMSE = {rmse:.2e}")
    print(f"  Translation: [5, 0, 0]")
    print(f"  Scale recovered: {transform['s']:.4f}")

    assert rmse < 1e-10, f"RMSE should be ~0, got {rmse}"
    print("  PASSED")


def test_rotation_invariance():
    """Test that pure rotation results in ~0 RMSE after alignment."""
    np.random.seed(42)

    # Create random mesh
    mesh_a = np.random.randn(1000, 3)

    # Rotate by 45 degrees around z-axis
    theta = np.pi / 4
    R = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])
    mesh_b = mesh_a @ R.T

    # Align
    mesh_a_aligned, _ = procrustes_align(mesh_a, mesh_b)

    # Compute RMSE
    diff = mesh_a_aligned - mesh_b
    rmse = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))

    print(f"\nRotation test: RMSE = {rmse:.2e}")
    print(f"  Rotation: 45 degrees around z-axis")
    assert rmse < 1e-10, f"RMSE should be ~0, got {rmse}"
    print("  PASSED")


def test_scale_with_allow_scale():
    """Test that scale difference → ~0 RMSE when allow_scale=True."""
    np.random.seed(42)

    mesh_a = np.random.randn(1000, 3)
    mesh_b = mesh_a * 2.0  # Double the scale

    # Align with scale
    mesh_a_aligned, transform = procrustes_align(mesh_a, mesh_b, allow_scale=True, return_transform=True)

    diff = mesh_a_aligned - mesh_b
    rmse = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))

    print(f"\nScale test (allow_scale=True): RMSE = {rmse:.2e}")
    print(f"  True scale: 2.0")
    print(f"  Recovered scale: {transform['s']:.4f}")
    assert rmse < 1e-10, f"RMSE should be ~0, got {rmse}"
    assert abs(transform['s'] - 2.0) < 1e-6, f"Scale should be ~2.0, got {transform['s']}"
    print("  PASSED")


def test_scale_without_allow_scale():
    """Test that scale difference → RMSE > 0 when allow_scale=False."""
    np.random.seed(42)

    mesh_a = np.random.randn(1000, 3)
    mesh_b = mesh_a * 2.0  # Double the scale

    # Align without scale (rigid only)
    mesh_a_aligned, transform = rigid_align(mesh_a, mesh_b, return_transform=True)

    diff = mesh_a_aligned - mesh_b
    rmse = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))

    print(f"\nScale test (allow_scale=False): RMSE = {rmse:.4f}")
    print(f"  Scale factor: {transform['s']:.4f} (should be 1.0)")
    assert rmse > 0.1, f"RMSE should be > 0 for uncompensated scale, got {rmse}"
    assert abs(transform['s'] - 1.0) < 1e-6, f"Scale should be 1.0, got {transform['s']}"
    print("  PASSED (RMSE > 0 as expected for uncompensated scale)")


def test_combined_transform():
    """Test alignment under combined translation + rotation + scale."""
    np.random.seed(42)

    mesh_a = np.random.randn(1000, 3)

    # Apply: translate, rotate, scale
    theta = np.pi / 6  # 30 degrees
    R = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])
    scale = 1.5
    translation = np.array([3.0, -2.0, 1.0])

    mesh_b = scale * (mesh_a @ R.T) + translation

    # Align
    mesh_a_aligned, transform = procrustes_align(mesh_a, mesh_b, allow_scale=True, return_transform=True)

    diff = mesh_a_aligned - mesh_b
    rmse = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))

    print(f"\nCombined transform test: RMSE = {rmse:.2e}")
    print(f"  True scale: {scale}")
    print(f"  Recovered scale: {transform['s']:.4f}")
    assert rmse < 1e-10, f"RMSE should be ~0, got {rmse}"
    assert abs(transform['s'] - scale) < 1e-6, f"Scale should be ~{scale}, got {transform['s']}"
    print("  PASSED")


def test_aligned_vertex_rmse_helper():
    """Test the high-level aligned_vertex_rmse function."""
    np.random.seed(42)

    mesh_a = np.random.randn(1000, 3)
    mesh_b = mesh_a + np.array([5.0, -3.0, 2.0])  # Translate

    rmse = aligned_vertex_rmse(mesh_a, mesh_b)

    print(f"\naligned_vertex_rmse test: RMSE = {rmse:.2e}")
    assert rmse < 1e-10, f"RMSE should be ~0, got {rmse}"
    print("  PASSED")


def run_all_tests():
    """Run all Procrustes tests."""
    print("=" * 60)
    print("PROCRUSTES ALIGNMENT TESTS")
    print("=" * 60)

    test_translation_invariance()
    test_rotation_invariance()
    test_scale_with_allow_scale()
    test_scale_without_allow_scale()
    test_combined_transform()
    test_aligned_vertex_rmse_helper()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
