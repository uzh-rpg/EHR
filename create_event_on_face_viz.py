#!/usr/bin/env python3
"""
3D visualization: events falling onto a FLAME face mesh from a 45-degree angle.

Shows the fitted FLAME mesh rendered from a rotated viewpoint with event camera
events projected onto the mesh surface as colored dots (red=positive, blue=negative).

Usage:
    python create_event_on_face_viz.py \
        --data-dir /home/samuel/data/FINAL/Mouth \
        --fit-dir /home/samuel/data/FINAL/Mouth/teaser/cm-only-s8-w70/flame_fitting \
        --output /home/samuel/data/FINAL/presentations/event_on_mesh_3d.gif \
        --angle 45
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

from submodules.flame_lib.FLAME import FLAME
from submodules.flame_fitting.fitting_util import dict2obj
from utils.graphics_utils import (
    euler_angles_to_rotation_vector, batch_perspective_projection,
    batch_verts_clip_to_ndc, fov_to_focal, build_intrinsics
)
from utils.flow_3d import FlameMeshRasterizer, verts_to_camera_space, _project_cam_to_screen
from utils.general_utils import render_geometry, compute_vertex_normals
from utils.image_utils import compute_alignment_homography, transform_events_to_aligned_space
from tracker_base import convert_landmarks_mediapipe_to_dlib


def load_flame_model(config_path='config.json', device='cpu'):
    """Load FLAME model with minimal config."""
    import json
    with open(config_path) as f:
        cfg = json.load(f)

    flame_cfg = dict2obj({
        'flame_model_path': cfg['flame_model_path'],
        'flame_lmk_embedding_path': cfg['flame_lmk_embedding_path'],
        'shape_params': 300,
        'expression_params': 100,
        'n_shape': 300,
        'n_exp': 100,
        'n_tex': 50,
        'tex_space_path': cfg.get('tex_space_path', ''),
        'template_mesh_file_path': cfg.get('template_mesh_file_path', ''),
        'cropped_size': 256,
    })
    flame = FLAME(flame_cfg).to(device)
    flame.eval()
    return flame


def load_params(npz_path, device='cpu'):
    """Load FLAME parameters from npz."""
    d = np.load(npz_path, allow_pickle=True)
    params = {}
    for key in ['shape', 'exp', 'head_pose', 'jaw_pose', 'eye_pose', 'cam', 'fov']:
        if key in d:
            params[key] = torch.from_numpy(d[key]).float().to(device)
    return params


def build_rotation_matrix(angle_deg, axis='y'):
    """Build 3x3 rotation matrix around the given axis."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    if axis == 'y':
        return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32)
    elif axis == 'x':
        return torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float32)
    else:
        return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32)


def get_frame_timestamps_ns(data_dir: Path):
    """Frame timestamps from ETAP tracks."""
    etap_dir = data_dir / 'output/ETAP'
    tracks = sorted(etap_dir.glob('ETAP_track_*.npz'))
    if not tracks:
        raise FileNotFoundError(f"No ETAP tracks in {etap_dir}")
    n_frames = len(tracks) + 1
    ts = np.zeros(n_frames, dtype=np.float64)
    for i, f in enumerate(tracks):
        d = np.load(f, allow_pickle=True)
        ts[i] = float(d['t0'])
        ts[i + 1] = float(d['t1'])
    return (ts * 1e9).astype(np.int64)


@torch.no_grad()
def render_mesh_rotated(flame, params, R_extra, zoom_out, device, output_size=512):
    """Render FLAME mesh from a rotated viewpoint.

    Returns:
        rendered_img: [H, W, 3] uint8 RGB
        verts_cam: [V, 3] camera-space vertices (original camera)
        verts_cam_rotated: [V, 3] rotated camera-space vertices
        K_virtual: [3, 3] virtual camera intrinsics
        fg_mask: [H, W] binary foreground mask
    """
    verts, _, _ = flame(
        shape_params=params['shape'],
        expression_params=params['exp'],
        head_pose_params=params['head_pose'],
        jaw_pose_params=params['jaw_pose'],
        eye_pose_params=params.get('eye_pose', torch.zeros(1, 6, device=device)),
    )

    # Build original camera
    cam = params['cam']
    rot_vec = euler_angles_to_rotation_vector(cam[:, :3])
    camera_pose = torch.cat([rot_vec, cam[:, 3:]], dim=-1)
    fov = params['fov']
    focal = fov_to_focal(fov=fov, sensor_size=256)
    K_orig = build_intrinsics(focal_length=focal, image_size=256)[0]  # [3, 3]

    # Transform to camera space
    verts_cam = verts_to_camera_space(verts, camera_pose)[0]  # [V, 3]

    # Rotate around centroid
    centroid = verts_cam.mean(dim=0)
    verts_centered = verts_cam - centroid
    R_extra_dev = R_extra.to(device)
    verts_rotated = verts_centered @ R_extra_dev.T + centroid

    # Virtual camera: zoom out slightly to fit rotated face
    K_virtual = K_orig.clone()
    K_virtual[0, 0] /= zoom_out  # reduce focal length
    K_virtual[1, 1] /= zoom_out
    # Adjust principal point for larger output
    scale = output_size / 256.0
    K_virtual[0, 0] *= scale
    K_virtual[1, 1] *= scale
    K_virtual[0, 2] = output_size / 2.0
    K_virtual[1, 2] = output_size / 2.0

    # Project rotated vertices to screen for NDC computation
    screen_xy = _project_cam_to_screen(verts_rotated, K_virtual)  # [V, 2]

    # Build NDC from screen coords
    ndc_xy = (screen_xy / output_size - 0.5) * 2.0
    ndc_z = verts_rotated[:, 2]
    # Normalize z to [0, 1] range for depth
    z_min, z_max = ndc_z.min(), ndc_z.max()
    ndc_z_norm = (ndc_z - z_min) / (z_max - z_min + 1e-8)
    verts_ndc = torch.stack([ndc_xy[:, 0], ndc_xy[:, 1], ndc_z_norm], dim=-1)

    # Custom render: compute Phong shading with light in front of the virtual camera.
    # render_geometry's hardcoded light at (0,0,10) doesn't work for rotated views.
    faces_np = flame.faces_tensor.cpu().numpy()
    faces_t = torch.from_numpy(faces_np).to(device)
    normals = compute_vertex_normals(verts=verts_rotated, faces=faces_t)  # [V, 3]

    # Light comes from the virtual camera direction (behind the viewer)
    # Virtual camera looks along +Z in camera space, so light at centroid + (0, 0, -10)
    light_pos = centroid + torch.tensor([0.0, 0.0, -10.0], device=device)
    light_dir = light_pos - verts_rotated  # [V, 3]
    light_dir = light_dir / (light_dir.norm(dim=-1, keepdim=True) + 1e-8)

    # Simple diffuse shading
    diff = torch.clamp((normals * light_dir).sum(-1, keepdim=True), min=0.0)
    ambient = 0.15
    vertex_color = torch.clamp(ambient + 0.85 * diff, 0.0, 1.0).expand(-1, 3)

    # Rasterize using PyTorch3D with NDC vertices
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer import (
        OrthographicCameras, MeshRenderer, MeshRasterizer,
        RasterizationSettings, SoftPhongShader, PointLights, TexturesVertex
    )
    mesh = Meshes(verts=verts_ndc[None].float(), faces=torch.from_numpy(faces_np)[None].to(device))
    mesh.textures = TexturesVertex(verts_features=vertex_color[None])
    R_cam = torch.eye(3, device=device); R_cam[0,0] = -1; R_cam[1,1] = -1
    cameras = OrthographicCameras(device=device, R=R_cam[None], T=torch.zeros(1,3,device=device))
    raster_settings = RasterizationSettings(image_size=output_size, blur_radius=0.0, faces_per_pixel=1)
    lights = PointLights(device=device, location=[[0,0,0]], ambient_color=[[1,1,1]], diffuse_color=[[0,0,0]], specular_color=[[0,0,0]])
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftPhongShader(device=device, cameras=cameras, lights=lights))
    image = renderer(mesh)
    fg_mask = (image[0, ..., 3].cpu().numpy() > 0).astype(np.uint8)
    rendered_img = (image[0, ..., :3].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    return rendered_img, verts_cam, verts_rotated, K_virtual, fg_mask, camera_pose, K_orig


def main():
    parser = argparse.ArgumentParser(description='3D event-on-face visualization')
    parser.add_argument('--data-dir', type=str, default='/home/samuel/data/FINAL/Mouth')
    parser.add_argument('--fit-dir', type=str, default=None,
                        help='Flame fitting dir (default: data-dir/teaser/cm-only-s8-w70/flame_fitting)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output GIF path')
    parser.add_argument('--angle', type=float, default=45, help='Rotation angle in degrees')
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--output-size', type=int, default=512)
    parser.add_argument('--zoom-out', type=float, default=1.3, help='Zoom-out factor for rotated view')
    parser.add_argument('--event-radius', type=int, default=2, help='Event dot radius in pixels')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--stride', type=int, default=8, help='Keyframe stride')
    parser.add_argument('--window-fraction', type=float, default=0.125)
    parser.add_argument('--max-events-per-frame', type=int, default=50000)
    parser.add_argument('--bg-color', type=int, nargs=3, default=[240, 240, 240],
                        help='Background color RGB')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    fit_dir = Path(args.fit_dir) if args.fit_dir else data_dir / 'teaser/cm-only-s8-w70/flame_fitting'
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = data_dir / 'teaser' / 'event_on_mesh_3d.gif'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else 'cpu'

    # --- Load FLAME model ---
    print("Loading FLAME model...")
    flame = load_flame_model(device=device)

    # --- Load events ---
    print("Loading events...")
    ev = np.load(data_dir / 'events/events_all.npz')
    ev_x = ev['x'].astype(np.float64)
    ev_y = ev['y'].astype(np.float64)
    ev_t = ev['t'].astype(np.int64)
    ev_p = ev['p'].astype(np.float64)
    print(f"  {len(ev_x):,} events")

    # --- Frame timestamps ---
    frame_ts_ns = get_frame_timestamps_ns(data_dir)
    print(f"  {len(frame_ts_ns)} frame timestamps")

    # --- Get sensor dimensions ---
    rgb_paths = sorted((data_dir / 'imgs').glob('*.png'))
    img0 = cv2.imread(str(rgb_paths[0]))
    ORIG_H, ORIG_W = img0.shape[:2]
    print(f"  Sensor: {ORIG_W}x{ORIG_H}")

    # --- Alignment homography (for event coordinate transform) ---
    print("Computing alignment homography...")
    import mediapipe as mp
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True)
    img_rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(img_rgb)
    lm = results.multi_face_landmarks[0]
    lmks_478 = np.array([[l.x * ORIG_W, l.y * ORIG_H] for l in lm.landmark])
    lmks_68 = convert_landmarks_mediapipe_to_dlib(lmks_mp=lmks_478)
    align_M, align_scale = compute_alignment_homography(
        lmks_68, img0.shape[:2], output_size=256, transform_size=1024, standard='tracking')
    face_mesh.close()

    # --- Build rotation matrix ---
    R_extra = build_rotation_matrix(args.angle, axis='y')

    # --- Rasterizer for event hit-testing ---
    rasterizer = FlameMeshRasterizer(image_size=256).to(device)

    # --- Find fit files (intermediates or per-frame DECA baseline) ---
    int_files = sorted(fit_dir.glob('frame_*_intermediate_*.npz'))
    if int_files:
        mode = 'intermediates'
        fit_files = int_files
        print(f"  {len(fit_files)} intermediate fits")
    else:
        # DECA baseline: frame_00000.npz, frame_00001.npz, ...
        fit_files = sorted(fit_dir.glob('frame_*.npz'))
        mode = 'per_frame'
        print(f"  {len(fit_files)} per-frame fits (DECA baseline mode)")

    # --- Generate frames ---
    gif_frames = []
    output_size = args.output_size
    bg_color = tuple(args.bg_color)

    for npz_path in tqdm(fit_files, desc='Rendering'):
        params = load_params(npz_path, device=device)

        # Parse frame index and compute event time window
        stem = npz_path.stem
        if mode == 'intermediates':
            parts = stem.split('_')
            kf_idx = int(parts[1])
            int_idx = int(parts[3])
            alpha = int_idx / 8.0
            orig_frame_kf = kf_idx
            orig_frame_next = min(kf_idx + args.stride, len(frame_ts_ns) - 1)
        else:
            # Per-frame: frame_00042.npz -> frame index 42
            frame_idx = int(stem.split('_')[1])
            orig_frame_kf = frame_idx
            orig_frame_next = min(frame_idx + 1, len(frame_ts_ns) - 1)
            alpha = 0.5  # centre of interval to next frame

        # Render mesh from rotated viewpoint
        rendered_img, verts_cam, verts_rotated, K_virtual, fg_mask, camera_pose, K_orig = \
            render_mesh_rotated(flame, params, R_extra, args.zoom_out, device, output_size)

        # --- Get events for this frame ---
        if orig_frame_kf >= len(frame_ts_ns) or orig_frame_next >= len(frame_ts_ns):
            gif_frames.append(Image.fromarray(rendered_img))
            continue

        t_kf = frame_ts_ns[orig_frame_kf]
        t_next = frame_ts_ns[orig_frame_next]
        dt = t_next - t_kf
        t_centre = t_kf + alpha * dt
        half_window = dt * args.window_fraction / 2
        ev_mask = (ev_t >= int(t_centre - half_window)) & (ev_t < int(t_centre + half_window))

        if ev_mask.sum() < 10:
            gif_frames.append(Image.fromarray(rendered_img))
            continue

        # Transform events to aligned 256x256 space
        ev_slice = np.column_stack([ev_x[ev_mask], ev_y[ev_mask], ev_t[ev_mask].astype(float), ev_p[ev_mask]])
        ev_aligned = transform_events_to_aligned_space(ev_slice, align_M, align_scale, image_size=256)

        if len(ev_aligned) < 10:
            gif_frames.append(Image.fromarray(rendered_img))
            continue

        # Subsample if too many events
        if len(ev_aligned) > args.max_events_per_frame:
            idx = np.random.choice(len(ev_aligned), args.max_events_per_frame, replace=False)
            ev_aligned = ev_aligned[idx]

        # --- Rasterize from original camera to find which events hit the mesh ---
        with torch.no_grad():
            verts_all, _, _ = flame(
                shape_params=params['shape'],
                expression_params=params['exp'],
                head_pose_params=params['head_pose'],
                jaw_pose_params=params['jaw_pose'],
                eye_pose_params=params.get('eye_pose', torch.zeros(1, 6, device=device)),
            )
            clip = batch_perspective_projection(
                verts=verts_all, camera_pose=camera_pose,
                K=build_intrinsics(fov_to_focal(params['fov'], 256), 256),
                image_size=256, near=0.01, far=100.0)
            ndc = batch_verts_clip_to_ndc(clip)
            faces_batch = flame.faces_tensor.unsqueeze(0)
            pix_to_face, bary_coords, _ = rasterizer(ndc, faces_batch)

        # Lookup face/bary for each event
        ev_xy = torch.from_numpy(ev_aligned[:, :2]).float().to(device)
        xi = ev_xy[:, 0].long().clamp(0, 255)
        yi = ev_xy[:, 1].long().clamp(0, 255)
        face_idx = pix_to_face[0, yi, xi]
        on_face = face_idx >= 0

        if on_face.sum() < 5:
            gif_frames.append(Image.fromarray(rendered_img))
            continue

        # Get 3D positions on mesh surface via barycentric interpolation
        fid = face_idx[on_face]
        bary = bary_coords[0, yi[on_face], xi[on_face]]
        face_vert_idx = flame.faces_tensor[fid]
        P_verts = verts_cam[face_vert_idx]  # [M, 3, 3]
        P_3d = (bary.unsqueeze(-1) * P_verts).sum(dim=1)  # [M, 3]

        # Rotate 3D positions to virtual camera space
        centroid = verts_cam.mean(dim=0)
        P_centered = P_3d - centroid
        R_extra_dev = R_extra.to(device)
        P_rotated = P_centered @ R_extra_dev.T + centroid

        # Project to virtual camera screen
        event_screen = _project_cam_to_screen(P_rotated, K_virtual)  # [M, 2]
        event_screen_np = event_screen.cpu().numpy()
        polarities = ev_aligned[on_face.cpu().numpy(), 3]

        # --- Depth test: only show events visible from the virtual viewpoint ---
        # Rasterize the virtual view for zbuffer
        # (approximate: skip for now, just filter by screen bounds)

        # --- Composite events onto rendered mesh ---
        canvas = rendered_img.copy()
        # Set background to bg_color where there's no mesh
        bg_mask = fg_mask == 0
        canvas[bg_mask] = bg_color

        r = args.event_radius
        for j in range(len(event_screen_np)):
            ex_s, ey_s = int(event_screen_np[j, 0]), int(event_screen_np[j, 1])
            if 0 <= ex_s < output_size and 0 <= ey_s < output_size:
                color = (255, 50, 50) if polarities[j] > 0 else (50, 50, 255)
                cv2.circle(canvas, (ex_s, ey_s), r, color, -1)

        gif_frames.append(Image.fromarray(canvas))

    # --- Save GIF ---
    print(f"\nSaving GIF: {output_path} ({len(gif_frames)} frames)")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        for i, frame in enumerate(gif_frames):
            frame.save(tmpdir / f'{i:05d}.png')

        palette = tmpdir / 'palette.png'
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', str(tmpdir / '%05d.png'),
            '-vf', f'fps={args.fps},palettegen=max_colors=256:stats_mode=diff',
            str(palette)
        ], capture_output=True)
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', str(tmpdir / '%05d.png'),
            '-i', str(palette),
            '-lavfi', f'fps={args.fps},paletteuse=dither=bayer:bayer_scale=3',
            str(output_path)
        ], capture_output=True)

        # Also save mp4
        mp4_path = output_path.with_suffix('.mp4')
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', str(tmpdir / '%05d.png'),
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            str(mp4_path)
        ], capture_output=True)

    if output_path.exists():
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Done! {output_path} ({size_mb:.1f} MB)")
    if mp4_path.exists():
        print(f"MP4: {mp4_path}")


if __name__ == '__main__':
    main()
