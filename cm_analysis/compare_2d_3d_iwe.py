#!/usr/bin/env python3
"""
Side-by-side comparison of 2D flow IWE vs 3D flow IWE.

2D: rasterise per-vertex (NDC_t1 - NDC_t0) flow map → bilinear lookup → linear warp
3D: rasterise mesh geometry → per-event barycentric 3D interp → project to screen

Also includes zero-flow baseline to confirm CM signal exists at all.

Usage:
    python compare_2d_3d_iwe.py --data-dir /home/samuel/data/FINAL/4
    python compare_2d_3d_iwe.py --data-dir /home/samuel/data/FINAL/4 --frame-a 5 --frame-b 6
"""

import argparse
import os
import sys
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from submodules.flame_lib.FLAME import FLAME
from submodules.flame_fitting.fitting_util import dict2obj
from utils.graphics_utils import (
    fov_to_focal, build_intrinsics,
    batch_perspective_projection, batch_verts_clip_to_ndc,
    euler_angles_to_rotation_vector,
)
from utils.flame_flow import FlameFlowRasterizer
from utils.flow_3d import FlameMeshRasterizer, verts_to_camera_space, compute_per_event_warp_3d
from utils.contrast_max import (
    filter_events_to_mask, lookup_flow_at_events, warp_events, bilinear_splat,
)
from utils.config import load_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_flame_params(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in ['shape', 'exp', 'head_pose', 'jaw_pose', 'eye_pose', 'cam', 'fov']}


def flame_forward(flame, params, R, device, znear=0.01, zfar=100.0):
    """Run FLAME + project. Returns (vertices_model, ndc, camera_pose_tensor, Ks)."""
    shape = torch.from_numpy(params['shape']).float().to(device)
    exp   = torch.from_numpy(params['exp']).float().to(device)
    hp    = torch.from_numpy(params['head_pose']).float().to(device)
    jp    = torch.from_numpy(params['jaw_pose']).float().to(device)
    ep    = torch.from_numpy(params['eye_pose']).float().to(device)
    cam   = torch.from_numpy(params['cam']).float().to(device)
    fov_t = torch.tensor([float(params['fov'][0])], dtype=torch.float32, device=device)

    cam[:, :3] = euler_angles_to_rotation_vector(cam[:, :3])

    verts, _, _ = flame(shape_params=shape, expression_params=exp,
                        head_pose_params=hp, jaw_pose_params=jp, eye_pose_params=ep)
    focal = fov_to_focal(fov=fov_t, sensor_size=R)
    Ks    = build_intrinsics(focal_length=focal, image_size=R)
    clip  = batch_perspective_projection(verts=verts, camera_pose=cam,
                                         K=Ks, image_size=R, near=znear, far=zfar)
    ndc   = batch_verts_clip_to_ndc(clip)
    return verts, ndc, cam, Ks


def make_iwe_2d(events, flow_map_px, face_mask, H, t_ref=0.5, abs_polarity=False):
    """2D flow IWE: flow-map lookup + linear warp."""
    face_ev = filter_events_to_mask(events, face_mask)
    if face_ev.shape[0] < 50:
        return torch.zeros(H, H, device=events.device), 0, 0.0
    flow_ev = lookup_flow_at_events(face_ev, flow_map_px)
    warped  = warp_events(face_ev, flow_ev, t_ref)
    pol     = face_ev[:, 3].abs() if abs_polarity else face_ev[:, 3]
    iwe     = bilinear_splat(warped, pol, H, H)
    return iwe, face_ev.shape[0], iwe.var().item()


def make_iwe_3d(events, pix_to_face, bary_coords, face_mask,
                verts_cam_t0, verts_cam_t1, faces, K, H, t_ref=0.5, abs_polarity=False):
    """3D flow IWE: barycentric 3D interp + perspective project."""
    face_ev = filter_events_to_mask(events, face_mask)
    if face_ev.shape[0] < 50:
        return torch.zeros(H, H, device=events.device), 0, 0.0
    warped, _ = compute_per_event_warp_3d(
        events_xytp=face_ev,
        pix_to_face=pix_to_face,
        bary_coords=bary_coords,
        verts_cam_t0=verts_cam_t0,
        verts_cam_t1=verts_cam_t1,
        faces=faces,
        K=K,
        t_ref=t_ref,
    )
    pol = face_ev[:, 3].abs() if abs_polarity else face_ev[:, 3]
    iwe = bilinear_splat(warped, pol, H, H)
    return iwe, face_ev.shape[0], iwe.var().item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", "-d", required=True)
    parser.add_argument("--config",  default="config.json")
    parser.add_argument("--device",  default="cuda:0")
    parser.add_argument("--frame-a", type=int, default=0)
    parser.add_argument("--frame-b", type=int, default=None)
    parser.add_argument("--output",  default=None)
    args = parser.parse_args()

    data_dir   = Path(args.data_dir)
    flame_dir  = data_dir / "output" / "flame_fitting"
    events_path = data_dir / "events" / "events_all.npz"
    device     = args.device
    frame_a    = args.frame_a
    frame_b    = args.frame_b if args.frame_b is not None else frame_a + 1
    out_path   = Path(args.output) if args.output else \
                 data_dir / "output" / f"iwe_2d_vs_3d_{frame_a}_{frame_b}.png"

    R = 256  # fitting resolution

    # ── Load FLAME ──────────────────────────────────────────────────────────
    cfg = load_config(args.config)
    flame_cfg = dict2obj({
        'flame_model_path':        cfg['flame_model_path'],
        'flame_lmk_embedding_path': cfg['flame_lmk_embedding_path'],
        'tex_space_path':          cfg['tex_space_path'],
        'tex_type': 'BFM', 'shape_params': 300, 'expression_params': 100,
        'pose_params': 6, 'tex_params': 50, 'use_face_contour': False,
        'cropped_size': 256, 'batch_size': 1,
    })
    flame = FLAME(flame_cfg).to(device)
    faces_tensor = flame.faces_tensor          # [F, 3]
    faces_batch  = faces_tensor.unsqueeze(0)   # [1, F, 3]

    # ── Load fits ────────────────────────────────────────────────────────────
    fit_a = flame_dir / f"frame_{frame_a:03d}_fit_000.npz"
    fit_b = flame_dir / f"frame_{frame_b:03d}_fit_000.npz"
    if not fit_a.exists() or not fit_b.exists():
        print(f"ERROR: missing fits:\n  {fit_a}\n  {fit_b}")
        return 1

    params_a = load_flame_params(fit_a)
    params_b = load_flame_params(fit_b)
    print(f"Loaded fits: frame {frame_a} and {frame_b}")

    # ── FLAME forward (no grad needed for this comparison) ───────────────────
    # We use cam_a as the fixed reference camera for BOTH t0 and t1 to replicate
    # the EFT intermediate context where camera is fixed between keyframes.
    with torch.no_grad():
        verts_a, ndc_a, cam_a, Ks_a = flame_forward(flame, params_a, R, device)
        # Project verts_b through cam_a (fixed camera) for a fair comparison
        verts_b, _, _, _ = flame_forward(flame, params_b, R, device)
        from utils.graphics_utils import fov_to_focal, build_intrinsics, batch_perspective_projection, batch_verts_clip_to_ndc
        fov_a_t = torch.tensor([float(params_a['fov'][0])], device=device)
        focal_a = fov_to_focal(fov_a_t, R)
        Ks_a_fixed = build_intrinsics(focal_a, R)
        clip_b_fixed = batch_perspective_projection(verts_b, cam_a, Ks_a_fixed, R)
        ndc_b_fixed = batch_verts_clip_to_ndc(clip_b_fixed)

    # ── 2D flow rasteriser (fixed camera) ───────────────────────────────────
    rast_2d = FlameFlowRasterizer(image_size=R).to(device)
    vertex_flow = ndc_b_fixed[:, :, :2] - ndc_a[:, :, :2]     # [1, V, 2]  fixed cam
    with torch.no_grad():
        flow_map, face_mask_2d_t = rast_2d(ndc_a, faces_batch, vertex_flow)
    flow_map_px  = flow_map[0] * (R / 2.0)                    # [R, R, 2] pixels
    face_mask_2d = face_mask_2d_t[0]                           # [R, R]

    # ── 3D geometry rasteriser ───────────────────────────────────────────────
    rast_3d = FlameMeshRasterizer(image_size=R).to(device)
    with torch.no_grad():
        pix_to_face, bary_coords, face_mask_3d_t = rast_3d(ndc_a, faces_batch)
    pix_to_face = pix_to_face[0]     # [R, R]
    bary_coords  = bary_coords[0]    # [R, R, 3]
    face_mask_3d = face_mask_3d_t[0] # [R, R]

    # Camera-space vertices — both through cam_a (matches fixed-camera EFT context)
    with torch.no_grad():
        verts_cam_a = verts_to_camera_space(verts_a, cam_a)[0]  # [V, 3]
        verts_cam_b = verts_to_camera_space(verts_b, cam_a)[0]  # [V, 3]

    # ── Load events ──────────────────────────────────────────────────────────
    ev_data = np.load(events_path)
    if 'events' in ev_data:
        e = ev_data['events']
        ev_x, ev_y, ev_t, ev_p = e[:, 0], e[:, 1], e[:, 2], e[:, 3]
    else:
        ev_x, ev_y, ev_t, ev_p = ev_data['x'], ev_data['y'], ev_data['t'], ev_data['p']

    import cv2
    sample = cv2.imread(str(sorted((data_dir / "imgs").iterdir())[0]))
    img_H, img_W = sample.shape[:2]

    fps = 30.0
    frame_period_ns = int(1e9 / fps)
    t_min_ev = int(ev_t.min())
    t_start  = t_min_ev + frame_a * frame_period_ns
    t_end    = t_min_ev + frame_b * frame_period_ns
    mask_ev  = (ev_t >= t_start) & (ev_t < t_end)
    n_total  = int(mask_ev.sum())
    print(f"Events in window: {n_total:,}")

    if n_total < 100:
        print("ERROR: too few events in window")
        return 1

    ex = ev_x[mask_ev].astype(np.float64) / img_W * R
    ey = ev_y[mask_ev].astype(np.float64) / img_H * R
    et = (ev_t[mask_ev].astype(np.float64) - t_start) / (t_end - t_start)
    ep_arr = ev_p[mask_ev].astype(np.float64)
    events = torch.from_numpy(
        np.stack([ex, ey, et, ep_arr], axis=1)
    ).float().to(device)

    # ── Build IWEs ───────────────────────────────────────────────────────────
    with torch.no_grad():
        # Signed polarity (default) — positive and negative events cancel
        iwe_zero, n_zero, var_zero = make_iwe_2d(
            events, torch.zeros_like(flow_map_px), face_mask_2d, R)
        iwe_2d,   n_2d,   var_2d   = make_iwe_2d(
            events, flow_map_px, face_mask_2d, R)
        iwe_3d,   n_3d,   var_3d   = make_iwe_3d(
            events, pix_to_face, bary_coords, face_mask_3d,
            verts_cam_a, verts_cam_b, faces_tensor, Ks_a[0], R)

        # Polarity-agnostic (abs) — counts events, no cancellation
        iwe_zero_abs, _, var_zero_abs = make_iwe_2d(
            events, torch.zeros_like(flow_map_px), face_mask_2d, R, abs_polarity=True)
        iwe_2d_abs,   _, var_2d_abs   = make_iwe_2d(
            events, flow_map_px, face_mask_2d, R, abs_polarity=True)
        iwe_3d_abs,   _, var_3d_abs   = make_iwe_3d(
            events, pix_to_face, bary_coords, face_mask_3d,
            verts_cam_a, verts_cam_b, faces_tensor, Ks_a[0], R, abs_polarity=True)

    diff = (iwe_3d - iwe_2d).cpu().numpy()

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'Condition':<22} {'Events':>8} {'Var (signed)':>14} {'Var (|p|)':>12}")
    print("-" * 60)
    print(f"{'Zero flow':<22} {n_zero:>8,} {var_zero:>14.6f} {var_zero_abs:>12.6f}")
    print(f"{'2D flow':<22} {n_2d:>8,} {var_2d:>14.6f} {var_2d_abs:>12.6f}")
    print(f"{'3D flow (fixed cam)':<22} {n_3d:>8,} {var_3d:>14.6f} {var_3d_abs:>12.6f}")
    if var_zero > 0:
        print(f"\nSigned  — 2D/zero: {var_2d/var_zero:.3f}x   3D/zero: {var_3d/var_zero:.3f}x   3D/2D: {var_3d/var_2d:.4f}x")
    if var_zero_abs > 0:
        print(f"|p|     — 2D/zero: {var_2d_abs/var_zero_abs:.3f}x   3D/zero: {var_3d_abs/var_zero_abs:.3f}x   3D/2D: {var_3d_abs/var_2d_abs:.4f}x")
    print(f"\nDiff map max abs: {np.abs(diff).max():.4f} px")
    print("Note: 3D approach uses cam_a as fixed reference for both t0 and t1 vertices.")
    print("      2D approach accounts for separate cam_a/cam_b cameras (different frames).")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    mask_np = face_mask_2d.cpu().numpy()

    def plot_iwe(ax, iwe, title, vmax=None):
        data = iwe.cpu().numpy()
        vm = vmax or max(np.abs(data).max(), 1e-6)
        ax.imshow(data, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-vm, vcenter=0, vmax=vm))
        ax.contour(mask_np, levels=[0.5], colors='lime', linewidths=0.6)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    # Row 0: signed polarity
    vmax_s = max(iwe_zero.abs().max().item(), iwe_2d.abs().max().item(), iwe_3d.abs().max().item(), 1e-6)
    plot_iwe(axes[0,0], iwe_zero, f"Zero flow (signed)\nvar={var_zero:.5f}", vmax_s)
    plot_iwe(axes[0,1], iwe_2d,   f"2D flow (signed)\nvar={var_2d:.5f}", vmax_s)
    plot_iwe(axes[0,2], iwe_3d,   f"3D flow (signed)\nvar={var_3d:.5f}", vmax_s)
    dmax = max(np.abs(diff).max(), 1e-6)
    im = axes[0,3].imshow(diff, cmap='RdBu_r',
                           norm=TwoSlopeNorm(vmin=-dmax, vcenter=0, vmax=dmax))
    axes[0,3].contour(mask_np, levels=[0.5], colors='lime', linewidths=0.6)
    axes[0,3].set_title(f"Diff (3D − 2D)\nmax abs={dmax:.4f}", fontsize=10)
    axes[0,3].axis('off')
    fig.colorbar(im, ax=axes[0,3], fraction=0.046, pad=0.04)

    # Row 1: absolute polarity
    vmax_a = max(iwe_zero_abs.abs().max().item(), iwe_2d_abs.abs().max().item(),
                 iwe_3d_abs.abs().max().item(), 1e-6)
    plot_iwe(axes[1,0], iwe_zero_abs, f"Zero flow (|p|)\nvar={var_zero_abs:.5f}", vmax_a)
    plot_iwe(axes[1,1], iwe_2d_abs,   f"2D flow (|p|)\nvar={var_2d_abs:.5f}", vmax_a)
    plot_iwe(axes[1,2], iwe_3d_abs,   f"3D flow (|p|)\nvar={var_3d_abs:.5f}", vmax_a)

    # Bar chart
    ax = axes[1,3]
    labels = ['Zero', '2D', '3D']
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, [var_zero, var_2d, var_3d], w, label='signed', color='#3498db')
    ax.bar(x + w/2, [var_zero_abs, var_2d_abs, var_3d_abs], w, label='|p|', color='#e67e22')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('IWE Variance'); ax.set_title('Variance comparison', fontsize=10)
    ax.legend(fontsize=9)

    fig.suptitle(
        f"IWE: 2D vs 3D flow — frames {frame_a}→{frame_b} — {data_dir.name}  "
        f"({n_total:,} events)",
        fontsize=13, fontweight='bold',
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
