#!/usr/bin/env python3
"""
Re-render outputs from cached FLAME fitting results.

Reads .npz files from output/flame_fitting/ and creates:
- output/imgs/         : Rendered head mesh WITHOUT texture
- output/imgs_texture/ : Rendered head mesh WITH texture

Usage:
    python rerender_outputs.py --data-dir /home/samuel/data/FINAL/4
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def get_output_filename(npz_path):
    """Convert npz filename to output image filename.

    frame_000_fit_000.npz -> 000000.jpg (keyframe 0)
    frame_000_intermediate_001.npz -> 000001.jpg
    frame_000_intermediate_007.npz -> 000007.jpg
    frame_001_fit_000.npz -> 000008.jpg (keyframe 1)
    """
    name = npz_path.stem
    parts = name.split('_')
    frame_idx = int(parts[1])

    if 'intermediate' in name:
        inter_idx = int(parts[3])
        global_idx = frame_idx * 8 + inter_idx
    else:  # keyframe (fit_000)
        global_idx = frame_idx * 8

    return f'{global_idx:06d}.jpg'


def render_textured(tracker, params):
    """Render FLAME head mesh with texture.

    Args:
        tracker: EFTTracker instance
        params: Dict with FLAME parameters

    Returns:
        np.ndarray: [H, W, 3] RGB uint8 image of rendered textured mesh
    """
    from utils.graphics_utils import (
        fov_to_focal, build_intrinsics,
        batch_perspective_projection, batch_verts_clip_to_ndc,
        euler_angles_to_rotation_vector
    )

    with torch.no_grad():
        device = tracker.device

        # Convert params to tensors
        shape = torch.from_numpy(params['shape']).float().to(device)
        exp = torch.from_numpy(params['exp']).float().to(device)
        head_pose = torch.from_numpy(params['head_pose']).float().to(device)
        jaw_pose = torch.from_numpy(params['jaw_pose']).float().to(device)
        eye_pose = torch.from_numpy(params.get('eye_pose',
                    np.zeros([1, 6], dtype=np.float32))).float().to(device)
        tex = torch.from_numpy(params['tex']).float().to(device)
        light = torch.from_numpy(params['light']).float().to(device)
        cam = torch.from_numpy(params['cam']).float().to(device)
        fov = torch.from_numpy(params['fov']).float().to(device)

        # Build camera intrinsics
        focal = fov_to_focal(fov, tracker.H)
        Ks = build_intrinsics(focal, tracker.H)

        # Convert cam euler angles to rotation vectors
        cam_rotvec = cam.clone()
        cam_rotvec[:, :3] = euler_angles_to_rotation_vector(cam[:, :3])

        # FLAME forward pass
        vertices, _, _ = tracker.flame(
            shape_params=shape,
            expression_params=exp,
            head_pose_params=head_pose,
            jaw_pose_params=jaw_pose,
            eye_pose_params=eye_pose
        )

        # Project to NDC for rendering
        verts_clip = batch_perspective_projection(
            verts=vertices, camera_pose=cam_rotvec,
            K=Ks, image_size=tracker.H, near=tracker.znear, far=tracker.zfar)
        verts_ndc_3d = batch_verts_clip_to_ndc(verts_clip)

        # Textured rendering
        texture = torch.clamp(tracker.flametex(tex), 0.0, 1.0)
        rendered_output = tracker.flame_texture_render(vertices, verts_ndc_3d, texture, light)
        rendered = rendered_output['images'][:, :3, :, :]
        rendered = rendered.permute(0, 2, 3, 1).detach().cpu().numpy()
        rendered = np.clip(rendered * 255, 0, 255).astype(np.uint8)

    return rendered[0]


def main():
    parser = argparse.ArgumentParser(description='Re-render outputs from cached FLAME fits')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to data directory (e.g., /home/samuel/data/FINAL/4)')
    parser.add_argument('--config', type=str, default='config.json',
                        help='Path to config file')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    flame_fitting_dir = data_dir / 'output' / 'flame_fitting'

    if not flame_fitting_dir.exists():
        print(f"ERROR: {flame_fitting_dir} does not exist")
        print("Run the FLAME fitting first with run_eft_spline_tracker.py")
        return

    # Create output directories
    imgs_dir = data_dir / 'output' / 'imgs'
    imgs_texture_dir = data_dir / 'output' / 'imgs_texture'
    imgs_dir.mkdir(parents=True, exist_ok=True)
    imgs_texture_dir.mkdir(parents=True, exist_ok=True)

    # Find all .npz files (keyframes and intermediates)
    keyframe_files = sorted(flame_fitting_dir.glob('frame_*_fit_000.npz'))
    intermediate_files = sorted(flame_fitting_dir.glob('frame_*_intermediate_*.npz'))
    all_files = sorted(keyframe_files + intermediate_files,
                       key=lambda p: get_output_filename(p))

    if not all_files:
        print(f"ERROR: No .npz files found in {flame_fitting_dir}")
        return

    # Check if we need to render textured (intermediates don't have mesh_rendered cached)
    need_texture_render = len(intermediate_files) > 0

    print(f"Found {len(keyframe_files)} keyframes, {len(intermediate_files)} intermediates")
    print(f"Total: {len(all_files)} frames to process")
    print(f"Output directories:")
    print(f"  Untextured: {imgs_dir}")
    print(f"  Textured:   {imgs_texture_dir}")
    print()

    # Initialize tracker only if we need to render textured for intermediates
    tracker = None
    if need_texture_render:
        print("Loading FLAME model for texture rendering...")
        from EFT_tracker import EFTTracker
        from utils.config import load_config
        cfg = load_config(args.config)
        cfg['use_matting'] = False
        tracker = EFTTracker(cfg)
        print("FLAME model loaded.\n")

    # Process each file
    for npz_path in tqdm(all_files, desc="Rendering"):
        try:
            npz_data = dict(np.load(npz_path, allow_pickle=True))
            out_filename = get_output_filename(npz_path)

            # Untextured: use cached shape_rendered
            if 'shape_rendered' in npz_data:
                untextured = npz_data['shape_rendered'][0]
                untextured_bgr = cv2.cvtColor(untextured.astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(imgs_dir / out_filename), untextured_bgr)
            else:
                print(f"\nWarning: {npz_path.name} missing shape_rendered")

            # Textured: use cached mesh_rendered if available, otherwise render
            if 'mesh_rendered' in npz_data:
                textured = npz_data['mesh_rendered'][0]
            else:
                # Re-render with texture (for intermediates)
                textured = render_textured(tracker, npz_data)

            textured_bgr = cv2.cvtColor(textured.astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(imgs_texture_dir / out_filename), textured_bgr)

        except Exception as e:
            print(f"\nError processing {npz_path.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\nDone! Saved {len(all_files)} images to each directory.")
    print(f"  Untextured: {imgs_dir}")
    print(f"  Textured:   {imgs_texture_dir}")


if __name__ == '__main__':
    main()
