#!/usr/bin/env python3
"""
3D visualization: events streaming in from the left and hitting a FLAME face mesh.

Events flow along a time axis (left → right) and land on the 3D face surface.
Events that haven't arrived yet float in space to the left; arrived events sit on the mesh.

Usage:
    python create_event_stream_viz.py \
        --data-dir /home/samuel/data/FINAL/Mouth \
        --fit-dir /home/samuel/data/FINAL/Mouth/Baselines/DECA_Baseline/params \
        --output /home/samuel/data/FINAL/Mouth/teaser/event_stream_3d.gif
"""
import argparse
import math
import numpy as np
import cv2
import torch
import subprocess
import tempfile
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))

# Reuse helpers from the static event-on-face script
from create_event_on_face_viz import (
    load_flame_model, load_params, build_rotation_matrix,
    get_frame_timestamps_ns
)
from utils.graphics_utils import (
    euler_angles_to_rotation_vector, batch_perspective_projection,
    batch_verts_clip_to_ndc, fov_to_focal, build_intrinsics
)
from utils.flow_3d import FlameMeshRasterizer, verts_to_camera_space, _project_cam_to_screen
from utils.general_utils import compute_vertex_normals
from utils.image_utils import compute_alignment_homography, transform_events_to_aligned_space
from tracker_base import convert_landmarks_mediapipe_to_dlib


def draw_grid_plane(canvas, verts_cam, centroid, R_extra, K_virtual, stream_extent,
                    output_size, stream_sign, n_lines=8, color=(180, 180, 195)):
    """Draw a vertical grid plane behind the event stream.

    The grid is a vertical plane (X-Y) positioned behind the face along the
    stream/time axis, like a backdrop showing where events are coming from.
    Grid lines run along Y (vertical) and along X (stream direction).
    """
    device = verts_cam.device
    R_extra_dev = R_extra.to(device)

    x_min, x_max = verts_cam[:, 0].min().item(), verts_cam[:, 0].max().item()
    y_min, y_max = verts_cam[:, 1].min().item(), verts_cam[:, 1].max().item()
    z_mid = centroid[2].item()
    face_w = x_max - x_min
    face_h = y_max - y_min

    # Grid is a vertical plane behind the stream
    # Stream goes in +X or -X depending on stream_sign
    # Place grid extending from face edge into the stream
    if stream_sign > 0:  # events come from +X (face looks right)
        x_start = x_max - face_w * 0.1
        x_end = x_max + stream_extent * 1.1
    else:
        x_start = x_min + face_w * 0.1
        x_end = x_min - stream_extent * 1.1

    y_lo = y_min - face_h * 0.1
    y_hi = y_max + face_h * 0.1

    # Draw vertical lines (constant X, varying Y) — time markers
    for i in range(n_lines + 1):
        frac = i / n_lines
        x_val = x_start + frac * (x_end - x_start)
        pts = torch.tensor([
            [x_val, y_lo, z_mid],
            [x_val, y_hi, z_mid],
        ], device=device).float()
        pts_r = (pts - centroid) @ R_extra_dev.T + centroid
        ps = _project_cam_to_screen(pts_r, K_virtual).cpu().numpy().astype(int)
        # Fade lines further from face
        alpha = 1.0 - 0.6 * frac
        c = tuple(int(v * alpha + 240 * (1 - alpha)) for v in color)
        cv2.line(canvas, tuple(ps[0]), tuple(ps[1]), c, 1, cv2.LINE_AA)

    # Draw horizontal lines (constant Y, varying X) — spatial markers
    for i in range(n_lines // 2 + 1):
        frac = i / (n_lines // 2)
        y_val = y_lo + frac * (y_hi - y_lo)
        pts = torch.tensor([
            [x_start, y_val, z_mid],
            [x_end, y_val, z_mid],
        ], device=device).float()
        pts_r = (pts - centroid) @ R_extra_dev.T + centroid
        ps = _project_cam_to_screen(pts_r, K_virtual).cpu().numpy().astype(int)
        cv2.line(canvas, tuple(ps[0]), tuple(ps[1]), color, 1, cv2.LINE_AA)

    return canvas


@torch.no_grad()
def render_mesh_and_setup(flame, params, R_extra, zoom_out, device, output_size=512):
    """Render FLAME mesh from rotated viewpoint, return all needed tensors."""
    verts, _, _ = flame(
        shape_params=params['shape'],
        expression_params=params['exp'],
        head_pose_params=params['head_pose'],
        jaw_pose_params=params['jaw_pose'],
        eye_pose_params=params.get('eye_pose', torch.zeros(1, 6, device=device)),
    )

    cam = params['cam']
    rot_vec = euler_angles_to_rotation_vector(cam[:, :3])
    camera_pose = torch.cat([rot_vec, cam[:, 3:]], dim=-1)
    fov = params['fov']
    focal = fov_to_focal(fov=fov, sensor_size=256)
    K_orig = build_intrinsics(focal_length=focal, image_size=256)[0]

    verts_cam = verts_to_camera_space(verts, camera_pose)[0]
    centroid = verts_cam.mean(dim=0)
    verts_centered = verts_cam - centroid
    R_extra_dev = R_extra.to(device)
    verts_rotated = verts_centered @ R_extra_dev.T + centroid

    # Virtual camera intrinsics
    K_virtual = K_orig.clone()
    K_virtual[0, 0] /= zoom_out
    K_virtual[1, 1] /= zoom_out
    scale = output_size / 256.0
    K_virtual[0, 0] *= scale
    K_virtual[1, 1] *= scale
    K_virtual[0, 2] = output_size / 2.0
    K_virtual[1, 2] = output_size / 2.0

    # NDC for rasterization
    screen_xy = _project_cam_to_screen(verts_rotated, K_virtual)
    ndc_xy = (screen_xy / output_size - 0.5) * 2.0
    ndc_z = verts_rotated[:, 2]
    z_min, z_max = ndc_z.min(), ndc_z.max()
    ndc_z_norm = (ndc_z - z_min) / (z_max - z_min + 1e-8)
    verts_ndc = torch.stack([ndc_xy[:, 0], ndc_xy[:, 1], ndc_z_norm], dim=-1)

    # Phong shading with light in front of virtual camera
    faces_np = flame.faces_tensor.cpu().numpy()
    faces_t = torch.from_numpy(faces_np).to(device)
    normals = compute_vertex_normals(verts=verts_rotated, faces=faces_t)
    light_pos = centroid + torch.tensor([0.0, 0.0, -10.0], device=device)
    light_dir = light_pos - verts_rotated
    light_dir = light_dir / (light_dir.norm(dim=-1, keepdim=True) + 1e-8)
    diff = torch.clamp((normals * light_dir).sum(-1, keepdim=True), min=0.0)
    vertex_color = torch.clamp(0.15 + 0.85 * diff, 0.0, 1.0).expand(-1, 3)

    # Render
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer import (
        OrthographicCameras, MeshRenderer, MeshRasterizer,
        RasterizationSettings, SoftPhongShader, PointLights, TexturesVertex
    )
    mesh = Meshes(verts=verts_ndc[None].float(), faces=torch.from_numpy(faces_np)[None].to(device))
    mesh.textures = TexturesVertex(verts_features=vertex_color[None])
    R_cam = torch.eye(3, device=device); R_cam[0, 0] = -1; R_cam[1, 1] = -1
    cameras = OrthographicCameras(device=device, R=R_cam[None], T=torch.zeros(1, 3, device=device))
    raster_settings = RasterizationSettings(image_size=output_size, blur_radius=0.0, faces_per_pixel=1)
    lights = PointLights(device=device, location=[[0, 0, 0]],
                         ambient_color=[[1, 1, 1]], diffuse_color=[[0, 0, 0]], specular_color=[[0, 0, 0]])
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftPhongShader(device=device, cameras=cameras, lights=lights))
    image = renderer(mesh)
    fg_mask = (image[0, ..., 3].cpu().numpy() > 0).astype(np.uint8)
    rendered_img = (image[0, ..., :3].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    return rendered_img, fg_mask, verts_cam, centroid, K_virtual, camera_pose, K_orig


def main():
    parser = argparse.ArgumentParser(description='3D event stream visualization')
    parser.add_argument('--data-dir', type=str, default='/home/samuel/data/FINAL/Mouth')
    parser.add_argument('--fit-dir', type=str, default=None)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--angle', type=float, default=-25,
                        help='Rotation angle in degrees. Negative = face looks right.')
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--output-size', type=int, default=512)
    parser.add_argument('--zoom-out', type=float, default=1.5, help='Zoom out (more to fit stream)')
    parser.add_argument('--event-radius', type=int, default=2)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--stream-length', type=float, default=0.3,
                        help='Length of the event stream trail as fraction of face width in 3D')
    parser.add_argument('--window-fraction', type=float, default=0.2,
                        help='Fraction of interval for event window (wider to see more stream)')
    parser.add_argument('--max-events-per-frame', type=int, default=30000)
    parser.add_argument('--bg-color', type=int, nargs=3, default=[255, 255, 255])
    parser.add_argument('--trail-alpha-min', type=float, default=0.3,
                        help='Opacity of oldest events in the trail (0=invisible, 1=full)')
    parser.add_argument('--face-y-range', type=float, nargs=2, default=[0.15, 0.85],
                        help='Crop events to this Y range of the aligned image (0=top, 1=bottom). '
                             'Default [0.15, 0.85] removes above eyebrows and below chin.')
    parser.add_argument('--grid', action='store_true', default=False,
                        help='Draw a reference grid on the time-space plane')
    parser.add_argument('--grid-lines', type=int, default=8,
                        help='Number of grid lines along each axis')
    parser.add_argument('--grid-color', type=int, nargs=3, default=[200, 200, 210])
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    fit_dir = Path(args.fit_dir) if args.fit_dir else data_dir / 'Baselines/DECA_Baseline/params'
    output_path = Path(args.output) if args.output else data_dir / 'teaser' / 'event_stream_3d.gif'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = args.device if torch.cuda.is_available() else 'cpu'

    print("Loading FLAME model...")
    flame = load_flame_model(device=device)

    print("Loading events...")
    ev = np.load(data_dir / 'events/events_all.npz')
    ev_x = ev['x'].astype(np.float64)
    ev_y = ev['y'].astype(np.float64)
    ev_t = ev['t'].astype(np.int64)
    ev_p = ev['p'].astype(np.float64)
    print(f"  {len(ev_x):,} events")

    frame_ts_ns = get_frame_timestamps_ns(data_dir)
    rgb_paths = sorted((data_dir / 'imgs').glob('*.png'))
    img0 = cv2.imread(str(rgb_paths[0]))
    ORIG_H, ORIG_W = img0.shape[:2]

    # Alignment homography
    print("Computing alignment homography...")
    import mediapipe as mp
    face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)
    img_rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(img_rgb)
    lm = results.multi_face_landmarks[0]
    lmks_478 = np.array([[l.x * ORIG_W, l.y * ORIG_H] for l in lm.landmark])
    lmks_68 = convert_landmarks_mediapipe_to_dlib(lmks_mp=lmks_478)
    align_M, align_scale = compute_alignment_homography(
        lmks_68, img0.shape[:2], output_size=256, transform_size=1024, standard='tracking')
    face_mesh.close()

    R_extra = build_rotation_matrix(args.angle, axis='y')
    rasterizer = FlameMeshRasterizer(image_size=256).to(device)

    # Find fit files
    int_files = sorted(fit_dir.glob('frame_*_intermediate_*.npz'))
    if int_files:
        mode = 'intermediates'
        fit_files = int_files
    else:
        fit_files = sorted(fit_dir.glob('frame_*.npz'))
        mode = 'per_frame'
    print(f"  {len(fit_files)} fits ({mode})")

    gif_frames = []
    output_size = args.output_size
    bg_color = np.array(args.bg_color, dtype=np.uint8)
    stream_sign = -1.0 if args.angle >= 0 else 1.0

    for npz_path in tqdm(fit_files, desc='Rendering'):
        params = load_params(npz_path, device=device)

        stem = npz_path.stem
        if mode == 'intermediates':
            parts = stem.split('_')
            kf_idx = int(parts[1])
            int_idx = int(parts[3])
            alpha = int_idx / 8.0
            orig_frame_kf = kf_idx
            orig_frame_next = min(kf_idx + args.stride, len(frame_ts_ns) - 1)
        else:
            frame_idx = int(stem.split('_')[1])
            orig_frame_kf = frame_idx
            orig_frame_next = min(frame_idx + 1, len(frame_ts_ns) - 1)
            alpha = 0.5

        # Render mesh
        rendered_img, fg_mask, verts_cam, centroid, K_virtual, camera_pose, K_orig = \
            render_mesh_and_setup(flame, params, R_extra, args.zoom_out, device, output_size)
        face_width = (verts_cam[:, 0].max() - verts_cam[:, 0].min()).item()
        stream_extent = face_width * args.stream_length

        # Get events
        if orig_frame_kf >= len(frame_ts_ns) or orig_frame_next >= len(frame_ts_ns):
            canvas = rendered_img.copy()
            canvas[fg_mask == 0] = bg_color
            gif_frames.append(Image.fromarray(canvas))
            continue

        t_kf = frame_ts_ns[orig_frame_kf]
        t_next = frame_ts_ns[orig_frame_next]
        dt = t_next - t_kf
        t_centre = t_kf + alpha * dt
        half_window = dt * args.window_fraction / 2
        t_lo = int(t_centre - half_window)
        t_hi = int(t_centre + half_window)
        ev_mask = (ev_t >= t_lo) & (ev_t < t_hi)

        if ev_mask.sum() < 10:
            canvas = rendered_img.copy()
            canvas[fg_mask == 0] = bg_color
            gif_frames.append(Image.fromarray(canvas))
            continue

        # Transform events to aligned space
        ev_slice = np.column_stack([ev_x[ev_mask], ev_y[ev_mask],
                                    ev_t[ev_mask].astype(float), ev_p[ev_mask]])
        ev_aligned = transform_events_to_aligned_space(ev_slice, align_M, align_scale, image_size=256)

        if len(ev_aligned) < 10:
            canvas = rendered_img.copy()
            canvas[fg_mask == 0] = bg_color
            gif_frames.append(Image.fromarray(canvas))
            continue

        # Filter to face Y range (remove events above eyebrows / below chin)
        y_lo = args.face_y_range[0] * 256
        y_hi = args.face_y_range[1] * 256
        y_mask = (ev_aligned[:, 1] >= y_lo) & (ev_aligned[:, 1] <= y_hi)
        ev_aligned = ev_aligned[y_mask]

        if len(ev_aligned) < 10:
            canvas = rendered_img.copy()
            canvas[fg_mask == 0] = bg_color
            gif_frames.append(Image.fromarray(canvas))
            continue

        # Subsample
        if len(ev_aligned) > args.max_events_per_frame:
            idx = np.random.choice(len(ev_aligned), args.max_events_per_frame, replace=False)
            ev_aligned = ev_aligned[idx]

        # Rasterize original view for hit-testing
        with torch.no_grad():
            verts_all, _, _ = flame(
                shape_params=params['shape'], expression_params=params['exp'],
                head_pose_params=params['head_pose'], jaw_pose_params=params['jaw_pose'],
                eye_pose_params=params.get('eye_pose', torch.zeros(1, 6, device=device)))
            clip = batch_perspective_projection(
                verts=verts_all, camera_pose=camera_pose,
                K=build_intrinsics(fov_to_focal(params['fov'], 256), 256),
                image_size=256, near=0.01, far=100.0)
            ndc = batch_verts_clip_to_ndc(clip)
            faces_batch = flame.faces_tensor.unsqueeze(0)
            pix_to_face, bary_coords, _ = rasterizer(ndc, faces_batch)

        # Find 3D positions on mesh
        ev_xy = torch.from_numpy(ev_aligned[:, :2]).float().to(device)
        xi = ev_xy[:, 0].long().clamp(0, 255)
        yi = ev_xy[:, 1].long().clamp(0, 255)
        face_idx = pix_to_face[0, yi, xi]
        on_face = face_idx >= 0

        if on_face.sum() < 5:
            canvas = rendered_img.copy()
            canvas[fg_mask == 0] = bg_color
            gif_frames.append(Image.fromarray(canvas))
            continue

        fid = face_idx[on_face]
        bary = bary_coords[0, yi[on_face], xi[on_face]]
        face_vert_idx = flame.faces_tensor[fid]
        P_verts = verts_cam[face_vert_idx]
        P_3d = (bary.unsqueeze(-1) * P_verts).sum(dim=1)  # [M, 3] on mesh surface

        # --- Time-based stream offset ---
        # Events have timestamps in ev_aligned[:, 2]. Normalize to [0, 1] within window.
        ev_times = ev_aligned[on_face.cpu().numpy(), 2]
        t_norm = (ev_times - t_lo) / (t_hi - t_lo + 1e-8)  # 0 = oldest, 1 = newest

        # Stream offset: older events (t_norm=0) are shifted along stream axis.
        # Newest events (t_norm=1) sit on the face.
        time_offset = torch.from_numpy((1.0 - t_norm) * stream_extent).float().to(device)
        P_3d_streamed = P_3d.clone()
        P_3d_streamed[:, 0] += stream_sign * time_offset

        # Rotate and project
        R_extra_dev = R_extra.to(device)
        P_centered = P_3d_streamed - centroid
        P_rotated = P_centered @ R_extra_dev.T + centroid
        event_screen = _project_cam_to_screen(P_rotated, K_virtual).cpu().numpy()
        polarities = ev_aligned[on_face.cpu().numpy(), 3]
        t_norm_on_face = t_norm  # for alpha blending

        # --- Composite ---
        canvas = rendered_img.copy()
        canvas[fg_mask == 0] = bg_color

        # Draw grid plane behind events
        if args.grid:
            draw_grid_plane(canvas, verts_cam, centroid, R_extra, K_virtual,
                           stream_extent, output_size, stream_sign,
                           n_lines=args.grid_lines,
                           color=tuple(args.grid_color))

        # Draw events with alpha based on time (newer = brighter)
        r = args.event_radius
        for j in range(len(event_screen)):
            ex_s, ey_s = int(event_screen[j, 0]), int(event_screen[j, 1])
            if 0 <= ex_s < output_size and 0 <= ey_s < output_size:
                # Alpha: oldest events are faint, newest are bright
                alpha_blend = args.trail_alpha_min + (1.0 - args.trail_alpha_min) * t_norm_on_face[j]

                if polarities[j] > 0:
                    color = np.array([255, 50, 50], dtype=np.float32)
                else:
                    color = np.array([50, 50, 255], dtype=np.float32)

                # Blend with background
                bg_pixel = canvas[ey_s, ex_s].astype(np.float32)
                blended = bg_pixel * (1 - alpha_blend) + color * alpha_blend
                canvas[ey_s, ex_s] = blended.clip(0, 255).astype(np.uint8)

                # Slightly larger dot for mid-stream events (not arrived yet)
                if t_norm_on_face[j] < 0.7 and r > 1:
                    cv2.circle(canvas, (ex_s, ey_s), 1, color.astype(int).tolist(), -1)

        gif_frames.append(Image.fromarray(canvas))

    # Save GIF + MP4
    print(f"\nSaving: {output_path} ({len(gif_frames)} frames)")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        for i, frame in enumerate(gif_frames):
            frame.save(tmpdir / f'{i:05d}.png')

        palette = tmpdir / 'palette.png'
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', str(tmpdir / '%05d.png'),
            '-vf', f'fps={args.fps},palettegen=max_colors=256:stats_mode=diff',
            str(palette)], capture_output=True)
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', str(tmpdir / '%05d.png'), '-i', str(palette),
            '-lavfi', f'fps={args.fps},paletteuse=dither=none',
            str(output_path)], capture_output=True)

        mp4_path = output_path.with_suffix('.mp4')
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', str(tmpdir / '%05d.png'),
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            str(mp4_path)], capture_output=True)

    if output_path.exists():
        print(f"Done! {output_path} ({output_path.stat().st_size/1024/1024:.1f} MB)")
    if mp4_path.exists():
        print(f"MP4: {mp4_path}")


if __name__ == '__main__':
    main()
