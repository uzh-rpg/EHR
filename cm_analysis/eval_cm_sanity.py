#!/usr/bin/env python3
"""
CM sanity check: visualise IWE with real FLAME flow vs zero flow.

Good flow should produce sharp edges (high variance); zero flow should be
blurry (low variance). This validates the CM signal before running full fitting.

Usage:
    python eval_cm_sanity.py --data-dir /home/samuel/data/FINAL/4
    python eval_cm_sanity.py --data-dir /home/samuel/data/FINAL/4 --frame-a 10 --frame-b 11
"""

import argparse
import os
import sys
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'

import warnings
warnings.filterwarnings('ignore')

import cv2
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
from utils.contrast_max import (
    warp_events, bilinear_splat, filter_events_to_mask, lookup_flow_at_events,
)
from utils.config import load_config


def load_flame_params(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in ['shape', 'exp', 'head_pose', 'jaw_pose', 'eye_pose', 'cam', 'fov']}


def flame_forward_ndc(flame, params, cam, fov, H, device, znear=0.01, zfar=100.0):
    """FLAME forward + project to NDC. Returns (vertices, ndc)."""
    shape = torch.from_numpy(params['shape']).float().to(device)
    exp = torch.from_numpy(params['exp']).float().to(device)
    hp = torch.from_numpy(params['head_pose']).float().to(device)
    jp = torch.from_numpy(params['jaw_pose']).float().to(device)
    ep = torch.from_numpy(params['eye_pose']).float().to(device)
    cam_t = torch.from_numpy(cam).float().to(device)
    fov_t = torch.tensor([fov], dtype=torch.float32, device=device)

    # Stored cam[:,:3] is Euler angles; batch_perspective_projection expects axis-angle
    cam_t[:, :3] = euler_angles_to_rotation_vector(cam_t[:, :3])

    verts, _, _ = flame(shape_params=shape, expression_params=exp,
                        head_pose_params=hp, jaw_pose_params=jp, eye_pose_params=ep)
    focal = fov_to_focal(fov=fov_t, sensor_size=H)
    Ks = build_intrinsics(focal_length=focal, image_size=H)
    clip = batch_perspective_projection(verts=verts, camera_pose=cam_t,
                                        K=Ks, image_size=H, near=znear, far=zfar)
    ndc = batch_verts_clip_to_ndc(clip)
    return verts, ndc


def make_iwe(events_xytp, flow_field, face_mask, H, W, t_ref=0.5):
    """Filter events to face, lookup flow, warp, splat. Returns (iwe, n_events, variance)."""
    face_events = filter_events_to_mask(events_xytp, face_mask)
    if face_events.shape[0] < 50:
        return torch.zeros(H, W), 0, 0.0

    flow_at_ev = lookup_flow_at_events(face_events, flow_field)
    warped = warp_events(face_events, flow_at_ev, t_ref)
    iwe = bilinear_splat(warped, face_events[:, 3], H, W)
    return iwe, face_events.shape[0], iwe.var().item()


def main():
    parser = argparse.ArgumentParser(description="CM IWE sanity check")
    parser.add_argument("--data-dir", "-d", type=str, required=True)
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--frame-a", type=int, default=0,
                        help="First keyframe index")
    parser.add_argument("--frame-b", type=int, default=None,
                        help="Second keyframe index (default: frame-a + 1)")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--native-res", action="store_true",
                        help="Project FLAME at event camera resolution instead of 256×256")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    flame_dir = data_dir / "output" / "flame_fitting"
    events_path = data_dir / "events" / "events_all.npz"
    device = args.device

    frame_a = args.frame_a
    frame_b = args.frame_b if args.frame_b is not None else frame_a + 1
    output_path = Path(args.output) if args.output else data_dir / "output" / "cm_sanity.png"

    # Load FLAME
    cfg = load_config(args.config)
    flame_cfg = dict2obj({
        'flame_model_path': cfg['flame_model_path'],
        'flame_lmk_embedding_path': cfg['flame_lmk_embedding_path'],
        'tex_space_path': cfg['tex_space_path'],
        'tex_type': 'BFM', 'shape_params': 300, 'expression_params': 100,
        'pose_params': 6, 'tex_params': 50, 'use_face_contour': False,
        'cropped_size': 256, 'batch_size': 1,
    })
    flame = FLAME(flame_cfg).to(device)
    faces = flame.faces_tensor.unsqueeze(0)

    # Get image dimensions
    imgs_dir = data_dir / "imgs"
    sample = cv2.imread(str(sorted(imgs_dir.iterdir())[0]))
    img_H, img_W = sample.shape[:2]

    # Choose resolution for rasterisation + IWE
    if args.native_res:
        # Use a high resolution (capped at 1024 for memory)
        R = min(max(img_H, img_W), 1024)
        print(f"Mode: native resolution ({R}×{R})")
    else:
        R = 256
        print(f"Mode: fitting resolution ({R}×{R})")

    rasterizer = FlameFlowRasterizer(image_size=R).to(device)

    # Load fits
    fit_a_path = flame_dir / f"frame_{frame_a:03d}_fit_000.npz"
    fit_b_path = flame_dir / f"frame_{frame_b:03d}_fit_000.npz"
    if not fit_a_path.exists() or not fit_b_path.exists():
        print(f"ERROR: Need fits at {fit_a_path} and {fit_b_path}")
        return 1

    params_a = load_flame_params(fit_a_path)
    params_b = load_flame_params(fit_b_path)
    print(f"Loaded fits for frames {frame_a} and {frame_b}")

    # Camera setup: use each frame's own camera (full flow = camera + expression)
    cam_a = params_a['cam']
    cam_b = params_b['cam']
    fov_a = float(params_a['fov'][0])
    fov_b = float(params_b['fov'][0])

    # FLAME forward at both times — each with its own camera
    with torch.no_grad():
        _, ndc_a = flame_forward_ndc(flame, params_a, cam_a, fov_a, R, device)
        _, ndc_b = flame_forward_ndc(flame, params_b, cam_b, fov_b, R, device)

    # Per-vertex flow in NDC, rasterised to dense field
    vertex_flow = ndc_b[:, :, :2] - ndc_a[:, :, :2]  # [1, V, 2]
    flow_map, face_mask = rasterizer(ndc_a, faces, vertex_flow)
    flow_map_px = flow_map[0] * (R / 2.0)  # [R, R, 2] in pixel units
    face_mask_2d = face_mask[0]  # [R, R]

    flow_mag = flow_map_px.norm(dim=-1)
    on_face = face_mask_2d > 0.5
    print(f"Flow magnitude — mean: {flow_mag[on_face].mean():.2f} px, "
          f"max: {flow_mag.max():.2f} px")
    print(f"Face mask: {on_face.sum().item():.0f}/{R*R} pixels "
          f"({100*on_face.sum().item()/(R*R):.1f}%)")

    # Load events in the time window between frames A and B
    print(f"\nLoading events...")
    ev_data = np.load(events_path)
    if 'events' in ev_data:
        e = ev_data['events']
        ev_x, ev_y, ev_t, ev_p = e[:, 0], e[:, 1], e[:, 2], e[:, 3]
    else:
        ev_x, ev_y, ev_t, ev_p = ev_data['x'], ev_data['y'], ev_data['t'], ev_data['p']

    fps = 30.0
    frame_period_ns = int(1e9 / fps)
    t_min_ev = int(ev_t.min())
    t_start = t_min_ev + frame_a * frame_period_ns
    t_end = t_min_ev + frame_b * frame_period_ns
    mask = (ev_t >= t_start) & (ev_t < t_end)
    n_total = int(mask.sum())
    print(f"Events in [{frame_a}, {frame_b}) window: {n_total:,}")

    if n_total < 100:
        print("ERROR: Too few events in window")
        return 1

    # Build event tensor, scale to R×R, normalise t to [0, 1]
    ex = ev_x[mask].astype(np.float64) / img_W * R
    ey = ev_y[mask].astype(np.float64) / img_H * R
    et = (ev_t[mask].astype(np.float64) - t_start) / (t_end - t_start)
    ep = ev_p[mask].astype(np.float64)
    events = torch.from_numpy(np.stack([ex, ey, et, ep], axis=1)).float().to(device)
    print(f"Scaled events: {events.shape[0]:,}")

    # --- Generate IWEs ---
    with torch.no_grad():
        # 1) Real FLAME flow
        iwe_real, n_real, var_real = make_iwe(events, flow_map_px, face_mask_2d, R, R)

        # 2) Zero flow
        zero_flow = torch.zeros_like(flow_map_px)
        iwe_zero, n_zero, var_zero = make_iwe(events, zero_flow, face_mask_2d, R, R)

        # 3) Random flow (same magnitude distribution as real, but shuffled direction)
        rand_angles = torch.rand_like(flow_mag) * 2 * np.pi
        rand_flow = torch.stack([
            flow_mag * torch.cos(rand_angles),
            flow_mag * torch.sin(rand_angles),
        ], dim=-1)
        iwe_rand, n_rand, var_rand = make_iwe(events, rand_flow, face_mask_2d, R, R)

        # 4) Scaled FLAME flow (2× magnitude — should be worse than 1×)
        iwe_2x, n_2x, var_2x = make_iwe(events, flow_map_px * 2.0, face_mask_2d, R, R)

    print(f"\n{'Condition':<20} {'Events':>8} {'Variance':>12}")
    print("-" * 44)
    print(f"{'FLAME flow (1x)':<20} {n_real:>8,} {var_real:>12.4f}")
    print(f"{'Zero flow':<20} {n_zero:>8,} {var_zero:>12.4f}")
    print(f"{'Random flow':<20} {n_rand:>8,} {var_rand:>12.4f}")
    print(f"{'FLAME flow (2x)':<20} {n_2x:>8,} {var_2x:>12.4f}")

    ratio = var_real / var_zero if var_zero > 0 else float('inf')
    print(f"\nVariance ratio (real/zero): {ratio:.2f}x")
    if ratio > 1.1:
        print("-> FLAME flow produces SHARPER IWE than zero flow. CM signal is present.")
    else:
        print("-> WARNING: FLAME flow does not improve IWE sharpness much.")

    # --- Visualise ---
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    iwes = [iwe_real, iwe_zero, iwe_rand, iwe_2x]
    titles = [
        f"FLAME flow (1x)\nvar={var_real:.4f}",
        f"Zero flow\nvar={var_zero:.4f}",
        f"Random flow\nvar={var_rand:.4f}",
        f"FLAME flow (2x)\nvar={var_2x:.4f}",
    ]

    # Top row: IWEs
    vmax = max(iwe.abs().max().item() for iwe in iwes) or 1.0
    for i, (iwe, title) in enumerate(zip(iwes, titles)):
        ax = axes[0, i]
        im = ax.imshow(iwe.cpu().numpy(), cmap='RdBu_r',
                       norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
        ax.contour(face_mask_2d.cpu().numpy(), levels=[0.5], colors='lime',
                   linewidths=0.5)
        ax.set_title(title, fontsize=11)
        ax.axis('off')
    fig.colorbar(im, ax=axes[0, -1], fraction=0.046, pad=0.04, label='IWE intensity')

    # Bottom-left: flow magnitude
    ax = axes[1, 0]
    fm = flow_mag.cpu().numpy()
    im_flow = ax.imshow(fm, cmap='hot')
    ax.contour(face_mask_2d.cpu().numpy(), levels=[0.5], colors='cyan', linewidths=0.5)
    ax.set_title(f"Flow magnitude\nmean={fm[face_mask_2d.cpu().numpy() > 0.5].mean():.2f} px", fontsize=11)
    ax.axis('off')
    fig.colorbar(im_flow, ax=ax, fraction=0.046, pad=0.04, label='pixels')

    # Bottom-center: flow quiver
    ax = axes[1, 1]
    ax.imshow(face_mask_2d.cpu().numpy(), cmap='gray', alpha=0.3)
    step = max(8, R // 32)
    Y, X = np.mgrid[0:R:step, 0:R:step]
    U = flow_map_px[:, :, 0].cpu().numpy()[::step, ::step]
    V = flow_map_px[:, :, 1].cpu().numpy()[::step, ::step]
    mask_sub = face_mask_2d.cpu().numpy()[::step, ::step] > 0.5
    quiver_scale = max(50, flow_mag.max().item() * 10) if flow_mag.max().item() > 0 else 50
    ax.quiver(X[mask_sub], Y[mask_sub], U[mask_sub], V[mask_sub],
              color='red', scale=quiver_scale, width=0.003)
    ax.set_title("Flow vectors (on-face)", fontsize=11)
    ax.set_xlim(0, R)
    ax.set_ylim(R, 0)
    ax.axis('off')

    # Bottom-right: event density + face mask
    ax = axes[1, 2]
    ev_density = torch.zeros(R, R, device=device)
    ex_int = events[:, 0].long().clamp(0, R - 1)
    ey_int = events[:, 1].long().clamp(0, R - 1)
    ev_density.view(-1).scatter_add_(0, ey_int * R + ex_int,
                                     torch.ones_like(ex_int, dtype=torch.float32))
    ax.imshow(ev_density.cpu().numpy(), cmap='hot')
    ax.contour(face_mask_2d.cpu().numpy(), levels=[0.5], colors='cyan', linewidths=0.8)
    ax.set_title(f"Event density\n{n_total:,} events", fontsize=11)
    ax.axis('off')

    # Bottom far-right: variance bar chart
    ax = axes[1, 3]
    conditions = ['FLAME\n(1x)', 'Zero', 'Random', 'FLAME\n(2x)']
    variances = [var_real, var_zero, var_rand, var_2x]
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#3498db']
    bars = ax.bar(conditions, variances, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('IWE Variance')
    ax.set_title('Variance Comparison', fontsize=11)
    for bar, v in zip(bars, variances):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{v:.4f}', ha='center', va='bottom', fontsize=9)

    fig.suptitle(f"CM Sanity Check — Frames {frame_a}→{frame_b} — "
                 f"{Path(args.data_dir).name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
