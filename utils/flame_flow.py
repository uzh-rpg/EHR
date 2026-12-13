"""
Flow-from-FLAME module.

Derives dense per-pixel 2D optical flow from FLAME parameter changes between
two time-steps. The flow at vertex locations is computed by differencing the
2D projections, then rasterized to a dense per-pixel field using the
Pytorch3dRasterizer's barycentric interpolation.
"""

import torch
import torch.nn as nn
from pytorch3d.structures import Meshes
from pytorch3d.renderer.mesh import rasterize_meshes
from submodules.flame_fitting.fitting_util import dict2obj


class FlameFlowRasterizer(nn.Module):
    """
    Rasterizes per-vertex 2D flow into a dense per-pixel flow field using
    barycentric interpolation. Reuses the same rasterization approach as
    Pytorch3dRasterizer from renderer.py but specialised for flow output.
    """

    def __init__(self, image_size=256):
        super().__init__()
        raster_settings = {
            'image_size': image_size,
            'blur_radius': 0.0,
            'faces_per_pixel': 1,
            'bin_size': None,
            'max_faces_per_bin': None,
            'perspective_correct': False,
        }
        self.raster_settings = dict2obj(raster_settings)

    def forward(self, vertices_ndc, faces, vertex_flow):
        """
        Args:
            vertices_ndc: [B, V, 3] vertices in NDC space (used for rasterization geometry).
            faces: [B, F, 3] face indices (long).
            vertex_flow: [B, V, 2] per-vertex 2D flow vectors.

        Returns:
            flow_map: [B, H, W, 2] dense per-pixel flow field.
            face_mask: [B, H, W] binary mask (1 where mesh is visible).
        """
        # Pytorch3d expects negated xy for screen-space rasterization.
        # We must also negate the flow vectors so that the rasterized flow
        # is in the same (screen-space) coordinate system as pixel coordinates.
        fixed_verts = vertices_ndc.clone()
        fixed_verts[..., :2] = -fixed_verts[..., :2]
        fixed_flow = -vertex_flow  # match the negated screen-space convention
        meshes = Meshes(verts=fixed_verts.float(), faces=faces.long())

        rs = self.raster_settings
        pix_to_face, zbuf, bary_coords, dists = rasterize_meshes(
            meshes,
            image_size=rs.image_size,
            blur_radius=rs.blur_radius,
            faces_per_pixel=rs.faces_per_pixel,
            bin_size=rs.bin_size,
            max_faces_per_bin=rs.max_faces_per_bin,
            perspective_correct=rs.perspective_correct,
        )
        # pix_to_face: [B, H, W, 1], bary_coords: [B, H, W, 1, 3]

        face_mask = (pix_to_face > -1).float().squeeze(-1)  # [B, H, W]

        B = vertices_ndc.shape[0]
        N, H, W, K, _ = bary_coords.shape  # K=1

        # Gather per-face vertex flow: [B*F, 3, 2]
        # Build face_flow from fixed_flow (screen-space convention) and faces
        face_flow = _gather_face_attributes(fixed_flow, faces)  # [B, F, 3, 2]
        face_flow_flat = face_flow.view(B * faces.shape[1], 3, 2)  # [B*F, 3, 2]

        # Index into face attributes using pix_to_face
        mask = pix_to_face == -1
        pix_to_face_safe = pix_to_face.clone()
        pix_to_face_safe[mask] = 0

        D = 2  # flow has 2 channels
        idx = pix_to_face_safe.view(N * H * W * K, 1, 1).expand(N * H * W * K, 3, D)
        pixel_face_vals = face_flow_flat.gather(0, idx).view(N, H, W, K, 3, D)

        # Barycentric interpolation
        pixel_vals = (bary_coords[..., None] * pixel_face_vals).sum(dim=-2)  # [B, H, W, K, D]
        pixel_vals[mask] = 0
        flow_map = pixel_vals[:, :, :, 0, :]  # [B, H, W, 2]

        return flow_map, face_mask


def _gather_face_attributes(vertex_attrs, faces):
    """
    Gather per-vertex attributes into per-face attributes.

    Args:
        vertex_attrs: [B, V, D]
        faces: [B, F, 3]

    Returns:
        face_attrs: [B, F, 3, D]
    """
    B, V, D = vertex_attrs.shape
    F_count = faces.shape[1]
    # Expand faces to gather: [B, F, 3] -> [B, F, 3, D]
    idx = faces.unsqueeze(-1).expand(B, F_count, 3, D)
    face_attrs = vertex_attrs.unsqueeze(1).expand(B, F_count, V, D)
    # Actually use proper gather
    face_attrs = torch.gather(
        vertex_attrs.unsqueeze(2).expand(B, V, 3, D).reshape(B, V * 3, D),
        1,
        faces.reshape(B, F_count * 3).unsqueeze(-1).expand(B, F_count * 3, D)
    ).reshape(B, F_count, 3, D)
    return face_attrs


def compute_flame_flow(
    flame_model,
    shape, exp_t0, exp_t1,
    head_pose_t0, head_pose_t1,
    jaw_pose_t0, jaw_pose_t1,
    eye_pose_t0, eye_pose_t1,
    camera_pose, fov, image_size,
    faces,
    znear=0.01, zfar=100.0,
    flow_rasterizer=None,
):
    """
    Compute dense per-pixel 2D flow from FLAME parameter changes.

    Takes FLAME params at t0 and t1, computes vertices at both times,
    projects to 2D screen coordinates, and rasterizes the vertex-level
    flow into a dense per-pixel flow field.

    Args:
        flame_model: FLAME model instance
        shape: [B, 300] shape code (shared across t0/t1)
        exp_t0, exp_t1: [B, 100] expression codes
        head_pose_t0, head_pose_t1: [B, 3] head pose
        jaw_pose_t0, jaw_pose_t1: [B, 3] jaw pose
        eye_pose_t0, eye_pose_t1: [B, 6] eye pose
        camera_pose: [B, 6] camera pose (rotation + translation)
        fov: scalar or tensor, field of view in degrees
        image_size: int, render resolution (assumes square)
        faces: [B, F, 3] or [F, 3] mesh face indices
        znear, zfar: near/far clipping planes
        flow_rasterizer: FlameFlowRasterizer instance (created if None)

    Returns:
        flow_map: [B, H, W, 2] per-pixel flow in NDC coordinates
        face_mask: [B, H, W] binary face mask
    """
    from utils.graphics_utils import (
        fov_to_focal, build_intrinsics,
        batch_perspective_projection, batch_verts_clip_to_ndc,
    )

    B = shape.shape[0]
    device = shape.device

    # Forward FLAME at t0
    verts_t0, _, _ = flame_model(
        shape_params=shape,
        expression_params=exp_t0,
        head_pose_params=head_pose_t0,
        jaw_pose_params=jaw_pose_t0,
        eye_pose_params=eye_pose_t0,
    )

    # Forward FLAME at t1
    verts_t1, _, _ = flame_model(
        shape_params=shape,
        expression_params=exp_t1,
        head_pose_params=head_pose_t1,
        jaw_pose_params=jaw_pose_t1,
        eye_pose_params=eye_pose_t1,
    )

    # Build camera intrinsics
    if not torch.is_tensor(fov):
        fov = torch.tensor([fov], dtype=torch.float32, device=device)
    focal = fov_to_focal(fov=fov, sensor_size=image_size)
    Ks = build_intrinsics(focal_length=focal, image_size=image_size)

    # Project both to NDC
    clip_t0 = batch_perspective_projection(
        verts=verts_t0, camera_pose=camera_pose,
        K=Ks, image_size=image_size, near=znear, far=zfar,
    )
    ndc_t0 = batch_verts_clip_to_ndc(clip_t0)  # [B, V, 3]

    clip_t1 = batch_perspective_projection(
        verts=verts_t1, camera_pose=camera_pose,
        K=Ks, image_size=image_size, near=znear, far=zfar,
    )
    ndc_t1 = batch_verts_clip_to_ndc(clip_t1)  # [B, V, 3]

    # Per-vertex 2D flow in NDC space
    vertex_flow = ndc_t1[:, :, :2] - ndc_t0[:, :, :2]  # [B, V, 2]

    # Ensure faces has batch dimension
    if faces.dim() == 2:
        faces = faces.unsqueeze(0).expand(B, -1, -1)

    # Rasterize flow
    if flow_rasterizer is None:
        flow_rasterizer = FlameFlowRasterizer(image_size=image_size).to(device)

    # Use t0 geometry for rasterization (defines the pixel-to-face mapping)
    flow_map, face_mask = flow_rasterizer(ndc_t0, faces, vertex_flow)

    return flow_map, face_mask
