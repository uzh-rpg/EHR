"""
3D-flow module for event-based Contrast Maximisation.

Replaces the 2D rasterised flow-map pipeline with exact per-event warp
positions computed in camera space.  The key difference:

  2D approach:  flow = project(v_t1) - project(v_t0)     (at each vertex)
                then bilinearly interpolate flow map at event position
                then:  x' = x + flow * (t_ref - t)

  3D approach:  barycentrically interpolate camera-space positions P_t0, P_t1
                linearly interpolate to t_ref in 3D:  P = P_t0 + t_ref*(P_t1-P_t0)
                project directly:  warped = screen(P)

The 3D approach is exact under perspective projection.  The 2D approach is a
linear approximation that is accurate only when scene depth is uniform (i.e.
projection is approximately orthographic).  The difference is visible when
triangles span regions with significantly different depth, or for points far
from the optical axis.

Gradient path:
  iwe.var()  →  iwe  →  warped_xy  →  P_tref  →  P1
              →  verts_cam_t1  →  vertices  →  FLAME params
"""

import torch
import torch.nn as nn
from pytorch3d.structures import Meshes
from pytorch3d.renderer.mesh import rasterize_meshes
from submodules.flame_fitting.fitting_util import dict2obj


# ---------------------------------------------------------------------------
# Camera-space utilities
# ---------------------------------------------------------------------------

def verts_to_camera_space(verts, camera_pose):
    """
    Transform model-space vertices to camera space (before perspective division).

    Replicates the first half of batch_perspective_projection so that
    gradients can flow through the 3D positions before projection.

    Args:
        verts:       [B, V, 3] model-space vertices
        camera_pose: [B, 6]    (axis-angle rotation + translation)
    Returns:
        verts_cam:   [B, V, 3] camera-space vertices
    """
    from utils.graphics_utils import build_view_matrix
    B = verts.shape[0]
    Rt = build_view_matrix(camera_pose)            # [B, 4, 4]
    Rt[:, :, [1, 2]] *= -1                         # OpenCV y/z flip (matches batch_perspective_projection)
    world2view = torch.linalg.inv(Rt)              # [B, 4, 4]
    verts_h = torch.cat(
        [verts, torch.ones(B, verts.shape[1], 1, device=verts.device, dtype=verts.dtype)],
        dim=-1,
    )                                              # [B, V, 4]
    cam_h = torch.bmm(verts_h, world2view.transpose(-1, -2))  # [B, V, 4]
    return cam_h[:, :, :3]                         # [B, V, 3]


def _project_cam_to_screen(P_cam, K):
    """
    Standard pinhole projection from camera space to pixel coordinates.

    All the sign flips in batch_perspective_projection → batch_verts_clip_to_ndc
    → batch_verts_ndc_to_screen cancel out to give the standard formula:
        px = fx * X/Z + cx
        py = fy * Y/Z + cy

    Args:
        P_cam: [N, 3] points in camera space
        K:     [3, 3] camera intrinsics
    Returns:
        screen_xy: [N, 2] pixel coordinates (differentiable)
    """
    fx = K[0, 0];  cx = K[0, 2]
    fy = K[1, 1];  cy = K[1, 2]
    x = fx * P_cam[:, 0] / P_cam[:, 2] + cx
    y = fy * P_cam[:, 1] / P_cam[:, 2] + cy
    return torch.stack([x, y], dim=-1)             # [N, 2]


# ---------------------------------------------------------------------------
# Geometry rasteriser
# ---------------------------------------------------------------------------

class FlameMeshRasterizer(nn.Module):
    """
    Rasterises the FLAME mesh to expose per-pixel face indices and barycentric
    coordinates.  Used as the basis for 3D per-event flow.

    Unlike FlameFlowRasterizer (which interpolates a 2D flow attribute),
    this module returns the raw rasterisation output so that any per-vertex
    attribute can be interpolated downstream in a differentiable way.
    """

    def __init__(self, image_size=256):
        super().__init__()
        self.raster_settings = dict2obj({
            'image_size': image_size,
            'blur_radius': 0.0,
            'faces_per_pixel': 1,
            'bin_size': None,
            'max_faces_per_bin': None,
            'perspective_correct': False,
        })

    def forward(self, vertices_ndc, faces):
        """
        Args:
            vertices_ndc: [B, V, 3] NDC vertices (rasterisation geometry)
            faces:        [B, F, 3] face indices (long)
        Returns:
            pix_to_face: [B, H, W]    face index per pixel, -1 = background
            bary_coords: [B, H, W, 3] barycentric coordinates
            face_mask:   [B, H, W]    float mask (1 on face, 0 off)
        """
        fixed = vertices_ndc.clone()
        fixed[..., :2] = -fixed[..., :2]           # PyTorch3D NDC convention (negate xy)
        meshes = Meshes(verts=fixed.float(), faces=faces.long())

        rs = self.raster_settings
        pix_to_face, _, bary_coords, _ = rasterize_meshes(
            meshes,
            image_size=rs.image_size,
            blur_radius=rs.blur_radius,
            faces_per_pixel=rs.faces_per_pixel,
            bin_size=rs.bin_size,
            max_faces_per_bin=rs.max_faces_per_bin,
            perspective_correct=rs.perspective_correct,
        )
        # pix_to_face: [B, H, W, 1] → [B, H, W]
        # bary_coords: [B, H, W, 1, 3] → [B, H, W, 3]
        pix_to_face = pix_to_face.squeeze(-1)
        bary_coords  = bary_coords.squeeze(-2)
        face_mask    = (pix_to_face > -1).float()
        return pix_to_face, bary_coords, face_mask


# ---------------------------------------------------------------------------
# Per-event 3D warp
# ---------------------------------------------------------------------------

def compute_per_event_warp_3d(
    events_xytp,      # [N, 4]  (x, y, t, p)  pixel coords, t ∈ [0, 1]
    pix_to_face,      # [H, W]  int64 face index per pixel (-1 = background)
    bary_coords,      # [H, W, 3] barycentric coordinates
    verts_cam_t0,     # [V, 3]  camera-space vertices at t0 (no gradient)
    verts_cam_t1,     # [V, 3]  camera-space vertices at t1 (gradient flows here)
    faces,            # [F, 3]  mesh face vertex indices
    K,                # [3, 3]  camera intrinsics
    t_ref=0.5,
):
    """
    Compute exact per-event warped screen positions using 3D FLAME motion.

    For each on-face event at pixel (x, y) with timestamp t ∈ [0, 1]:
      1. Look up which mesh face the pixel belongs to (rasterised at t0 geometry).
      2. Barycentrically interpolate the 3D camera-space surface point at t0 and t1.
      3. Linearly interpolate to t_ref in 3D:  P_tref = P0 + t_ref * (P1 - P0)
      4. Project P_tref to screen coords — this is the warped position.

    Unlike the 2D approach (which linearly extrapolates a projected flow vector),
    this correctly handles perspective: the same 3D motion produces different pixel
    displacements at different depths and off-axis positions.

    Args:
        events_xytp:  [N, 4]    events in pixel coords, t ∈ [0, 1]
        pix_to_face:  [H, W]    rasterised face index map (int64)
        bary_coords:  [H, W, 3] rasterised barycentric coordinates
        verts_cam_t0: [V, 3]    camera-space vertices at initial state (no grad)
        verts_cam_t1: [V, 3]    camera-space vertices at current state (has grad)
        faces:        [F, 3]    mesh face indices
        K:            [3, 3]    camera intrinsics
        t_ref:        float     reference timestamp (warp destination), default 0.5

    Returns:
        warped_xy: [N, 2]  warped pixel positions (differentiable w.r.t. verts_cam_t1)
        on_face:   [N]     boolean, True for events that hit the mesh
    """
    H, W = pix_to_face.shape

    xi = events_xytp[:, 0].long().clamp(0, W - 1)
    yi = events_xytp[:, 1].long().clamp(0, H - 1)

    face_idx = pix_to_face[yi, xi]   # [N]
    on_face  = face_idx >= 0          # [N]

    # Fall back gracefully if no events hit the mesh
    if not on_face.any():
        return events_xytp[:, :2].clone(), on_face

    fid  = face_idx[on_face]                               # [M]
    bary = bary_coords[yi[on_face], xi[on_face]]           # [M, 3]

    # Gather 3D vertex positions for each event's face: [M, 3 verts, 3 coords]
    face_vert_idx = faces[fid]                             # [M, 3]
    P0_verts = verts_cam_t0[face_vert_idx]                 # [M, 3, 3]
    P1_verts = verts_cam_t1[face_vert_idx]                 # [M, 3, 3]

    # Barycentric interpolation → surface point in camera space
    P0 = (bary.unsqueeze(-1) * P0_verts).sum(dim=1)       # [M, 3]
    P1 = (bary.unsqueeze(-1) * P1_verts).sum(dim=1)       # [M, 3]  ← gradient here

    # Linearly interpolate to reference time in 3D
    P_tref = P0 + t_ref * (P1 - P0)                       # [M, 3]

    # Project to screen coordinates
    warped_m = _project_cam_to_screen(P_tref, K)           # [M, 2]

    # Assemble: off-face events keep their original pixel positions (zero gradient)
    warped_xy = events_xytp[:, :2].clone()
    warped_xy[on_face] = warped_m

    return warped_xy, on_face
