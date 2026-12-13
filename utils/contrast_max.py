"""
Contrast Maximisation (CM) module for event-based self-supervised loss.

Given events and a per-pixel flow field, warps events to a reference time
and splats them into an Image of Warped Events (IWE). The variance of the
IWE serves as the CM objective: correct flow produces sharp, high-variance
IWEs.
"""

import math

import torch
import torch.nn.functional as F


def warp_events(events_xytp, flow_at_events, t_ref):
    """
    Warp events to a reference time using per-event flow vectors.

    Args:
        events_xytp: [N, 4] tensor (x, y, t, p) — event coordinates,
                     timestamps (arbitrary units), and polarity.
        flow_at_events: [N, 2] tensor (flow_x, flow_y) at each event location.
        t_ref: scalar, reference timestamp to warp to (same units as t).

    Returns:
        warped_xy: [N, 2] — warped (x', y') coordinates (float).
    """
    dt = t_ref - events_xytp[:, 2]  # [N]
    warped_x = events_xytp[:, 0] + flow_at_events[:, 0] * dt
    warped_y = events_xytp[:, 1] + flow_at_events[:, 1] * dt
    return torch.stack([warped_x, warped_y], dim=-1)  # [N, 2]


def bilinear_splat(warped_xy, polarities, H, W):
    """
    Differentiable bilinear splatting of events into an image.

    Each warped event is distributed to its 4 nearest integer pixel
    locations with bilinear weights, weighted by polarity. Uses
    non-in-place operations to preserve autograd graph.
    """
    x = warped_xy[:, 0]
    y = warped_xy[:, 1]

    # Floor coordinates (detached for indexing, float for weight computation)
    x0 = x.detach().floor().long()
    y0 = y.detach().floor().long()
    x1 = x0 + 1
    y1 = y0 + 1

    # Bilinear weights (differentiable w.r.t. warped_xy)
    wx = x - x0.float()
    wy = y - y0.float()

    w00 = (1 - wx) * (1 - wy)
    w01 = (1 - wx) * wy
    w10 = wx * (1 - wy)
    w11 = wx * wy

    p = polarities.float()

    # Accumulate each corner into a separate flat tensor, then sum.
    # Using zeros + scatter_add (non-in-place via torch.zeros) per corner
    # ensures autograd can track the weights.
    iwe = torch.zeros(H * W, dtype=warped_xy.dtype, device=warped_xy.device)

    for dx, dy, w in [(x0, y0, w00), (x0, y1, w01), (x1, y0, w10), (x1, y1, w11)]:
        mask = (dx >= 0) & (dx < W) & (dy >= 0) & (dy < H)
        if mask.any():
            idx = dy[mask] * W + dx[mask]
            vals = (w * p)[mask]
            # Non-in-place: create new tensor each time
            contrib = torch.zeros_like(iwe)
            contrib.scatter_add_(0, idx, vals)
            iwe = iwe + contrib

    return iwe.view(H, W)


def compute_iwe_variance(events_xytp, flow_at_events, t_ref, H, W):
    """
    Full CM pipeline: warp → splat → variance.

    Args:
        events_xytp: [N, 4] (x, y, t, p)
        flow_at_events: [N, 2] (flow_x, flow_y)
        t_ref: reference timestamp
        H, W: image dimensions for splatting

    Returns:
        variance: scalar tensor — variance of the IWE (higher = sharper).
    """
    warped_xy = warp_events(events_xytp, flow_at_events, t_ref)
    iwe = bilinear_splat(warped_xy, events_xytp[:, 3], H, W)
    return iwe.var()


def filter_events_to_mask(events_xytp, mask):
    """
    Keep only events that fall within a binary mask.

    Args:
        events_xytp: [N, 4] (x, y, t, p)
        mask: [H, W] binary tensor (1 = keep, 0 = discard)

    Returns:
        filtered_events: [M, 4] where M <= N
    """
    x = events_xytp[:, 0].long()
    y = events_xytp[:, 1].long()
    H, W = mask.shape
    in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    on_face = torch.zeros(events_xytp.shape[0], dtype=torch.bool,
                          device=events_xytp.device)
    on_face[in_bounds] = mask[y[in_bounds], x[in_bounds]] > 0.5
    return events_xytp[on_face]


def compute_patch_regions(landmarks_68_screen, padding_factor=0.3, H=256, W=256):
    """
    Compute bounding box regions for mouth and eyes from projected 68 landmarks.

    Uses the standard dlib 68-point layout:
      - Mouth:     landmarks 48–67 (20 points)
      - Right eye: landmarks 36–41 (6 points)
      - Left eye:  landmarks 42–47 (6 points)

    Args:
        landmarks_68_screen: [68, 2] tensor or ndarray in pixel coordinates.
        padding_factor: fraction of region size to add as padding on each side.
        H, W: image dimensions for clamping.

    Returns:
        dict of region_name -> (x_min, y_min, x_max, y_max) in pixel coords.
    """
    if torch.is_tensor(landmarks_68_screen):
        lmk = landmarks_68_screen.detach()
    else:
        lmk = torch.from_numpy(landmarks_68_screen)

    regions = {}
    for name, idx_start, idx_end in [
        ('mouth', 48, 68),
        ('right_eye', 36, 42),
        ('left_eye', 42, 48),
    ]:
        pts = lmk[idx_start:idx_end, :2]
        x_min, y_min = pts.min(dim=0).values
        x_max, y_max = pts.max(dim=0).values

        pad_x = (x_max - x_min) * padding_factor
        pad_y = (y_max - y_min) * padding_factor

        regions[name] = (
            max(0.0, (x_min - pad_x).item()),
            max(0.0, (y_min - pad_y).item()),
            min(float(W), (x_max + pad_x).item()),
            min(float(H), (y_max + pad_y).item()),
        )

    return regions


def compute_patch_iwe_loss(face_events, warped_xy, regions, H, W,
                           min_events=30, patch_weights=None):
    """
    Compute weighted sum of per-patch IWE variances.

    Events are partitioned by their *original* position into mouth, eye, and
    remaining regions.  Each patch is splatted into a local grid (cropped to
    its bounding box) so that variance is normalised by patch area.  A global
    IWE over all events is also computed (for visualisation and as a catch-all).

    Args:
        face_events:   [N, 4] (x, y, t, p) — events (original positions).
        warped_xy:     [N, 2] — warped positions (differentiable).
        regions:       dict from compute_patch_regions().
        H, W:          full image dimensions.
        min_events:    minimum events in a patch to include it in the loss.
        patch_weights: dict of region_name -> weight.
                       Default: mouth=1.0, right_eye=1.0, left_eye=1.0, global=0.5.

    Returns:
        total_var:   weighted sum of patch variances (scalar, differentiable).
        patch_stats: dict of region_name -> {n_events, variance, weight}.
        global_iwe:  [H, W] full IWE (for visualisation / logging).
    """
    if patch_weights is None:
        patch_weights = {
            'mouth': 1.0,
            'right_eye': 1.0,
            'left_eye': 1.0,
            'global': 0.5,
        }

    # Classify events by original position
    ex = face_events[:, 0]
    ey = face_events[:, 1]
    assigned = torch.zeros(face_events.shape[0], dtype=torch.bool,
                           device=face_events.device)
    region_masks = {}

    for name, (x_min, y_min, x_max, y_max) in regions.items():
        mask = (ex >= x_min) & (ex < x_max) & (ey >= y_min) & (ey < y_max) & ~assigned
        region_masks[name] = mask
        assigned = assigned | mask

    # Global IWE — all events, full image (for visualisation and catch-all)
    global_iwe = bilinear_splat(warped_xy, face_events[:, 3], H, W)

    total_var = torch.tensor(0.0, device=face_events.device)
    patch_stats = {}

    # Global patch
    global_var = global_iwe.var()
    w_global = patch_weights.get('global', 0.5)
    total_var = total_var + w_global * global_var
    patch_stats['global'] = {
        'n_events': int(face_events.shape[0]),
        'variance': global_var.item(),
        'weight': w_global,
    }

    # Per-region patches (splatted into local grids)
    for name, mask in region_masks.items():
        n = int(mask.sum().item())
        w = patch_weights.get(name, 1.0)
        if n < min_events:
            patch_stats[name] = {'n_events': n, 'variance': 0.0, 'weight': w}
            continue

        x_min, y_min, x_max, y_max = regions[name]
        ix_min, iy_min = int(x_min), int(y_min)
        ix_max, iy_max = int(math.ceil(x_max)), int(math.ceil(y_max))
        patch_h = max(iy_max - iy_min, 1)
        patch_w = max(ix_max - ix_min, 1)

        # Shift warped coords to local patch space (non-in-place for autograd)
        offset = torch.tensor([ix_min, iy_min],
                              device=warped_xy.device, dtype=warped_xy.dtype)
        patch_warped = warped_xy[mask] - offset

        patch_iwe = bilinear_splat(patch_warped, face_events[mask, 3],
                                   patch_h, patch_w)
        var = patch_iwe.var()
        total_var = total_var + w * var
        patch_stats[name] = {'n_events': n, 'variance': var.item(), 'weight': w}

    return total_var, patch_stats, global_iwe


def lookup_flow_at_events(events_xytp, flow_field):
    """
    Look up per-pixel flow at event locations using bilinear interpolation.

    Args:
        events_xytp: [N, 4] (x, y, t, p)
        flow_field: [H, W, 2] dense per-pixel flow

    Returns:
        flow_at_events: [N, 2]
    """
    H, W, _ = flow_field.shape
    # Normalize to [-1, 1] for grid_sample
    x_norm = 2.0 * events_xytp[:, 0] / (W - 1) - 1.0
    y_norm = 2.0 * events_xytp[:, 1] / (H - 1) - 1.0
    grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0).unsqueeze(0)  # [1, 1, N, 2]

    # flow_field: [H, W, 2] -> [1, 2, H, W]
    flow_chw = flow_field.permute(2, 0, 1).unsqueeze(0)  # [1, 2, H, W]
    sampled = F.grid_sample(flow_chw, grid, mode='bilinear',
                            padding_mode='zeros', align_corners=True)  # [1, 2, 1, N]
    return sampled[0, :, 0, :].permute(1, 0)  # [N, 2]
