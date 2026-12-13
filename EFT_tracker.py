import os
import sys
import io
import json
import logging
import pickle
import random
import time
import warnings
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import wandb
from tqdm import tqdm
from scipy.interpolate import splev

# Suppress TensorFlow and ABSL logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # FATAL only
os.environ['GLOG_minloglevel'] = '3'      # FATAL only
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'    # Suppress absl logging

# Disable MediaPipe GPU to avoid the "GPU support not available" warning
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'

# Suppress absl warnings and other warnings
logging.getLogger('absl').setLevel(logging.ERROR)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*inference_feedback_manager.*')
warnings.filterwarnings('ignore', message='.*GPU.*not available.*')
warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
warnings.filterwarnings("ignore", message="Can't initialize NVML")

# Suppress stderr during MediaPipe import (catches C-level warnings)
_original_stderr = sys.stderr
sys.stderr = io.StringIO()
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
finally:
    sys.stderr = _original_stderr

# Local imports
from tracker_base import Tracker
from utils.config import load_config
from utils.deca_inference_utils import create_deca_model, get_flame_code_from_deca
from utils.graphics_utils import (
    euler_angles_to_rotation_vector,
    fov_to_focal,
    build_intrinsics,
    batch_perspective_projection,
    batch_verts_clip_to_ndc,
    batch_verts_ndc_to_screen,
    rotation_vector_to_euler_angles
)
from utils.general_utils import prepare_batch_visualized_results, check_nan_in_dict
from utils.image_utils import image_align, get_face_mask, compute_alignment_homography, transform_events_to_aligned_space
from utils.loss_utils import compute_l1_distance_per_sample
from utils.mica_inference_utils import create_mica_model, get_shape_code_from_mica
from utils.mp2dlib import convert_landmarks_mediapipe_to_dlib
from utils.contrast_max import (
    compute_iwe_variance, filter_events_to_mask, lookup_flow_at_events,
    warp_events, bilinear_splat, compute_patch_regions, compute_patch_iwe_loss,
)
from utils.flame_flow import FlameFlowRasterizer, compute_flame_flow
from utils.flow_3d import FlameMeshRasterizer, verts_to_camera_space, compute_per_event_warp_3d
def _get_interpolated_landmarks_from_splines(tck_list, time, t_min, t_max):
    """Evaluate spline-interpolated landmarks at a given time."""
    num_landmarks = len(tck_list)
    landmarks = np.zeros((num_landmarks, 2), dtype=np.float32)
    t_range = t_max - t_min
    u = 0.0 if t_range <= 0 else max(0.0, min(1.0, (time - t_min) / t_range))
    for lid, tck in enumerate(tck_list):
        if tck is not None:
            xy = splev(u, tck)
            landmarks[lid, 0] = xy[0]
            landmarks[lid, 1] = xy[1]
    return landmarks

class EFTTracker(Tracker):
    def __init__(self, cfg: Dict[str, Any], tracker=None, etap=None, device: Optional[str] = None,
                 lightweight: bool = False):
        """Create the EFTTracker.
        Args:
            cfg: configuration dict (paths, image sizes, ETAP options)
            tracker: an instance of `flame-head-tracker.tracker_base.Tracker` (optional)
            etap: an ETAP model/wrapper that accepts voxel+queries and returns tracks
            device: torch device string, e.g. 'cuda:0' or 'cpu'
            lightweight: if True, skip loading FLAME/DECA/MICA (for preprocessing only)
        """

        # Initialize parent Tracker
        super().__init__(cfg, lightweight=lightweight)
        
        # Store config and optional components
        self.cfg = cfg
        self.tracker = tracker  # optional: FLAME tracker for image-based landmarks
        self.etap = etap        # optional: ETAP model wrapper/wrapper instance
        # Note: self.device is already set by parent class from cfg['device']

        # MediaPipe Detector
        base_options = python.BaseOptions(model_asset_path=cfg['mediapipe_face_landmarker_v2_path'])
        options = vision.FaceLandmarkerOptions(base_options=base_options,
                                               output_face_blendshapes=True,
                                               output_facial_transformation_matrixes=False,
                                               num_faces=1,
                                               min_face_detection_confidence=0.25,
                                               min_face_presence_confidence=0.25,
                                               min_tracking_confidence=0.25)
        self.mediapipe_detector = vision.FaceLandmarker.create_from_options(options)
    #-------------#
    #  Mediapipe  #
    #-------------#
    
    def load_imgs(self, path: Path):
        files = sorted(os.listdir(path))
        imgs = []
        for f in files:
            img = cv2.imread(os.path.join(path, f), cv2.IMREAD_COLOR)
            if img is None:
                continue
            imgs.append(img)
        return imgs
   
    def mediapipe_face_detection(self, img):
        """
        Run Mediapipe face detector
        input:
            - img: image data  numpy
        output:
            - lmks_dense: landmarks numpy [478, 2], the locations are in image scale
            - blend_scores: facial blendshapes numpy [52]
        """
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img) # convert numpy image to Mediapipe Image

        # Detect face landmarks from the input image.
        detection_result = self.mediapipe_detector.detect(image)

        if len(detection_result.face_blendshapes) == 0:
            return None, None

        # Post-process mediapipe face blendshape scores
        blend_scores = detection_result.face_blendshapes[0]
        blend_scores = np.array(list(map(lambda l: l.score, blend_scores)), dtype=np.float32)

        # Post-process mediapipe dense face landmarks, re-scale to image space 
        lmks_dense = detection_result.face_landmarks[0] # the first detected face
        lmks_dense = np.array(list(map(lambda l: np.array([l.x, l.y]), lmks_dense)))
        lmks_dense[:, 0] = lmks_dense[:, 0] * img.shape[1]
        lmks_dense[:, 1] = lmks_dense[:, 1] * img.shape[0]

        return lmks_dense, blend_scores

    
    # -------------------- #
    #   GPU memory mgmt    #
    def offload_fitting_models(self):
        """Move FLAME/DECA/MICA/renderer models to CPU to free GPU for ETAP."""
        self.flame = self.flame.cpu()
        self.flametex = self.flametex.cpu()
        self.flame_texture_render = self.flame_texture_render.cpu()
        self.deca = self.deca.cpu()
        self.mica = self.mica.cpu()
        if hasattr(self, 'ear_landmarker') and self.ear_landmarker is not None:
            self.ear_landmarker = self.ear_landmarker.cpu()
        if hasattr(self, 'video_matting_model') and self.video_matting_model is not None:
            self.video_matting_model = self.video_matting_model.cpu()
        torch.cuda.empty_cache()

    def reload_fitting_models(self):
        """Move FLAME/DECA/MICA/renderer models back to GPU for fitting."""
        self.flame = self.flame.to(self.device)
        self.flametex = self.flametex.to(self.device)
        self.flame_texture_render = self.flame_texture_render.to(self.device)
        self.deca = self.deca.to(self.device)
        self.mica = self.mica.to(self.device)
        if hasattr(self, 'ear_landmarker') and self.ear_landmarker is not None:
            self.ear_landmarker = self.ear_landmarker.to(self.device)
        if hasattr(self, 'video_matting_model') and self.video_matting_model is not None:
            self.video_matting_model = self.video_matting_model.to(self.device)
        torch.cuda.empty_cache()

    #---------- #
    #    ETAP   #
    #---------- #
    #Init Model
    def load_etap(self, etap_root: Union[str, Path], ckpt_path: Union[str, Path],
                device: Optional[str] = None, num_bins: int = 10, num_events: int = 60000,
                height: int = 480, width: int = 640):
        """
        import ETAP code and create converter+model on requested device.
        - etap_root: path to ETAP repo root (folder that contains `src/`).
        - ckpt_path: model checkpoint file.
        """
        
        etap_root = Path(etap_root)
        if not etap_root.exists():
            raise FileNotFoundError(f"ETAP root not found: {etap_root}")
        # Ensure ETAP src is importable:
        if str(etap_root) not in sys.path:
            sys.path.insert(0, str(etap_root))
        
        from src.representations import MixedDensityEventStack
        from src.model.etap.model import Etap

        self.etap_device = device or self.device
        self.etap_num_bins = int(num_bins)
        self.etap_num_events = int(num_events)
        self.etap_height = int(height)
        self.etap_width = int(width)

        # create converter
        self.etap_converter = MixedDensityEventStack(
            image_shape=(self.etap_height, self.etap_width),
            num_stacks=self.etap_num_bins,
            interpolation='bilinear',
            channel_overlap=True,
            centered_channels=False
        )
        # create model and load checkpoint
        # Chunk fnet to avoid OOM on high-res inputs (e.g. 1920x1080 with 50 slices)
        self.etap_model = Etap(num_in_channels=self.etap_num_bins, stride=4, window_len=8,
                               fnet_chunk_size=4)
        ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=True)
        self.etap_model.load_state_dict(ckpt)
        self.etap_model = self.etap_model.to(self.etap_device)

    # Event voxel representation
    def events_to_voxels(self, events_xy_t_p: np.ndarray, tracking_timestamps: np.ndarray):
        """
        Convert raw events to voxels for each timestamp in tracking_timestamps.
        - events_xy_t_p: ndarray (N,4) columns [x, y, t, p] where x,y are pixel coords
        and t is seconds, p is polarity (+1/-1).
        - tracking_timestamps: 1D array of times (seconds) at which to form voxel stacks.
        Returns: torch.FloatTensor shape (1, T, C, H, W) on self.etap_device (or (T,C,H,W) depending on model input).
        """
        if not hasattr(self, 'etap_converter'):
            raise RuntimeError('ETAP not loaded. Call load_etap(...) first.')
        

        # assume events are sorted by time
        t = events_xy_t_p[:, 2]
        xy = events_xy_t_p[:, :2]
        p = events_xy_t_p[:, 3]
        event_reprs = []
        # find indices for each timestamp
        indices = np.searchsorted(t, tracking_timestamps)
        for i_end in indices:
            i_start = max(i_end - self.etap_num_events, 0)
            # MixedDensityEventStack expects events as columns [x,y,t,p]
            ev = np.stack([xy[i_start:i_end, 0], xy[i_start:i_end, 1], t[i_start:i_end], p[i_start:i_end]], axis=1)
            ev_repr = self.etap_converter(ev)  # returns numpy array (C,H,W) or (num_stacks,...)
            event_reprs.append(ev_repr)
        voxels = np.stack(event_reprs, axis=0)  # T x C x H x W
        voxels_t = torch.from_numpy(voxels)[None].float().to(self.etap_device)  # add batch dim
        return voxels_t


    
    def track_landmarks_per_frame(self, imgs: List[np.ndarray], events: np.ndarray,
                                  frame_timestamps: np.ndarray, out_dir: Union[str, Path],
                                  iters: int = 6, verbose: bool = False,
                                  intra_slices: int = 50) -> List[Path]:
        """
        Track Mediapipe landmarks per frame interval.
        For each i, use landmarks from imgs[i] as queries and track across a stack of
        mixed-density voxels sampled within [t_i, t_{i+1}).
        We build ~`intra_slices` voxels by taking the last `num_events` up to each
        sub-timestamp inside the interval (no clamping to t_i), matching the demo.
        """
        out_dir = Path(out_dir)
        tracks_dir = out_dir / 'ETAP'
        tracks_dir.mkdir(parents=True, exist_ok=True)

        times = np.asarray(frame_timestamps).ravel()
        if times.size < 2:
            print('Not enough timestamps for per-frame tracking (need >= 2).')
            return []

        num_frames = min(len(imgs), len(times) - 1)
        saved_list: List[Path] = []

        # Precompute for fast event counts per interval
        t_all = events[:, 2] if events.size else np.empty((0,), dtype=float)
        is_sorted = t_all.size <= 1 or np.all(np.diff(t_all) >= 0)

        # Check how many frames are already cached
        cached_count = sum(1 for i in range(num_frames) if (tracks_dir / f'ETAP_track_{i:06d}.npz').exists())
        if cached_count == num_frames:
            print(f'  ✓ All {num_frames} ETAP track files cached, loading...')
            saved_list = [tracks_dir / f'ETAP_track_{i:06d}.npz' for i in range(num_frames)
                          if (tracks_dir / f'ETAP_track_{i:06d}.npz').exists()]
            idx_file = tracks_dir / 'per_frame_tracks_index.txt'
            with open(str(idx_file), 'w') as fh:
                for p in saved_list:
                    fh.write(str(p) + '\n')
            print('Wrote per-frame track index to', idx_file)
            return saved_list
        elif cached_count > 0:
            print(f'  ⚠ {cached_count}/{num_frames} ETAP tracks cached, running remaining...')

        print('Running landmark tracking per frame interval ...')
        with tqdm(total=num_frames, desc='Frames', position=0, leave=True) as pbar:
            # An info "bar" that is just a static line with changing description.
            info_bar = tqdm(total=1, position=1, leave=True, bar_format='{desc}')
            try:
                for i in range(num_frames):
                    # Skip if already cached
                    outp = tracks_dir / f'ETAP_track_{i:06d}.npz'
                    if outp.exists():
                        saved_list.append(outp)
                        pbar.update(1)
                        continue

                    t_start = float(times[i]); t_end = float(times[i + 1])

                    # Detect landmarks on the i-th frame
                    lmks_i, _ = self.mediapipe_face_detection(imgs[i])
                    if lmks_i is None or len(lmks_i) == 0:
                        if verbose:
                            info_bar.set_description_str(f'Frame {i}: t=[{t_start:.6f}, {t_end:.6f}) no landmarks')
                            info_bar.refresh()
                        pbar.update(1)
                        continue
                    queries = lmks_i[:, :2].astype(np.float32)

                    # Count events in the interval
                    if is_sorted:
                        i0 = int(np.searchsorted(t_all, t_start, side='left'))
                        i1 = int(np.searchsorted(t_all, t_end, side='left'))
                        n_ev = i1 - i0
                    else:
                        n_ev = int(((t_all >= t_start) & (t_all < t_end)).sum())

                    if verbose:
                        info_bar.set_description_str(
                            f'Frame {i}: t=[{t_start:.6f}, {t_end:.6f}) events={n_ev} queries={len(queries)}'
                        )
                        info_bar.refresh()

                    # Build a temporal stack of voxels within [t_i, t_{i+1}).
                    if intra_slices <= 1:
                        sub_ts = np.array([t_end], dtype=float)
                    else:
                        sub_ts = np.linspace(t_start, t_end, num=intra_slices, endpoint=False, dtype=float)
                        sub_ts[-1] = np.nextafter(t_end, -np.inf)

                    voxels_t = self.events_to_voxels(events, sub_ts)  # (1, T, C, H, W)

                    # Run ETAP
                    res = self.run_etap_queries(voxels_t, queries, iters=iters)
                    coords = res.get('coords_predicted')
                    vis = res.get('vis_predicted', None)

                    # Save per-frame
                    coords_np = coords.detach().cpu().numpy() if isinstance(coords, torch.Tensor) else np.asarray(coords)
                    vis_np = vis.detach().cpu().numpy() if (vis is not None and isinstance(vis, torch.Tensor)) else vis
                    np.savez_compressed(outp, coords=coords_np, visibility=vis_np,
                                        landmarks=queries, t0=t_start, t1=t_end)
                    saved_list.append(outp)

                    # Free GPU
                    try:
                        del voxels_t
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

                    pbar.update(1)
            finally:
                # Keep the info line visible but finalized
                info_bar.close()

        # Index file
        idx_file = tracks_dir / 'per_frame_tracks_index.txt'
        with open(str(idx_file), 'w') as fh:
            for p in saved_list:
                fh.write(str(p) + '\n')
        print('Wrote per-frame track index to', idx_file)

        return saved_list

    def track_landmarks_bidirectional(self, imgs: List[np.ndarray], events: np.ndarray,
                                      frame_timestamps: np.ndarray, out_dir: Union[str, Path],
                                      iters: int = 6, verbose: bool = False,
                                      intra_slices: int = 50) -> List[Path]:
        """
        Bidirectional ETAP landmark tracking per frame interval.
        For each interval [t_i, t_{i+1}):
          - Forward: detect landmarks on frame i, track forward through voxels
          - Backward: detect landmarks on frame i+1, track backward through flipped voxels
          - Merge: linear blend weighted by temporal position (trust forward at start, backward at end)
        """
        out_dir = Path(out_dir)
        tracks_dir = out_dir / 'ETAP'
        tracks_dir.mkdir(parents=True, exist_ok=True)

        times = np.asarray(frame_timestamps).ravel()
        if times.size < 2:
            print('Not enough timestamps for per-frame tracking (need >= 2).')
            return []

        num_frames = min(len(imgs), len(times) - 1)
        saved_list: List[Path] = []

        t_all = events[:, 2] if events.size else np.empty((0,), dtype=float)
        is_sorted = t_all.size <= 1 or np.all(np.diff(t_all) >= 0)

        # Check how many frames are already cached
        cached_count = sum(1 for i in range(num_frames) if (tracks_dir / f'ETAP_track_{i:06d}.npz').exists())
        if cached_count == num_frames:
            print(f'  ✓ All {num_frames} ETAP track files cached, loading...')
            saved_list = [tracks_dir / f'ETAP_track_{i:06d}.npz' for i in range(num_frames)
                          if (tracks_dir / f'ETAP_track_{i:06d}.npz').exists()]
            idx_file = tracks_dir / 'per_frame_tracks_index.txt'
            with open(str(idx_file), 'w') as fh:
                for p in saved_list:
                    fh.write(str(p) + '\n')
            print('Wrote per-frame track index to', idx_file)
            return saved_list
        elif cached_count > 0:
            print(f'  ⚠ {cached_count}/{num_frames} ETAP tracks cached, running remaining...')

        print('Running bidirectional landmark tracking per frame interval ...')
        with tqdm(total=num_frames, desc='Frames (bidir)', position=0, leave=True) as pbar:
            info_bar = tqdm(total=1, position=1, leave=True, bar_format='{desc}')
            try:
                for i in range(num_frames):
                    # Skip if already cached
                    outp = tracks_dir / f'ETAP_track_{i:06d}.npz'
                    if outp.exists():
                        saved_list.append(outp)
                        pbar.update(1)
                        continue

                    t_start = float(times[i]); t_end = float(times[i + 1])

                    # Detect landmarks on frame i (forward) and frame i+1 (backward)
                    lmks_i, _ = self.mediapipe_face_detection(imgs[i])
                    lmks_next, _ = self.mediapipe_face_detection(imgs[i + 1]) if (i + 1) < len(imgs) else (None, None)

                    if lmks_i is None and lmks_next is None:
                        if verbose:
                            info_bar.set_description_str(f'Frame {i}: no landmarks on either frame')
                            info_bar.refresh()
                        pbar.update(1)
                        continue

                    # Count events
                    if is_sorted:
                        i0 = int(np.searchsorted(t_all, t_start, side='left'))
                        i1 = int(np.searchsorted(t_all, t_end, side='left'))
                        n_ev = i1 - i0
                    else:
                        n_ev = int(((t_all >= t_start) & (t_all < t_end)).sum())

                    has_fwd = lmks_i is not None and len(lmks_i) > 0
                    has_bwd = lmks_next is not None and len(lmks_next) > 0

                    if verbose:
                        info_bar.set_description_str(
                            f'Frame {i}: t=[{t_start:.6f}, {t_end:.6f}) ev={n_ev} fwd={has_fwd} bwd={has_bwd}'
                        )
                        info_bar.refresh()

                    # Build voxels for the interval
                    if intra_slices <= 1:
                        sub_ts = np.array([t_end], dtype=float)
                    else:
                        sub_ts = np.linspace(t_start, t_end, num=intra_slices, endpoint=False, dtype=float)
                        sub_ts[-1] = np.nextafter(t_end, -np.inf)

                    voxels_t = self.events_to_voxels(events, sub_ts)  # (1, T, C, H, W)
                    T = voxels_t.shape[1]

                    coords_fwd_np = None
                    coords_bwd_np = None

                    # --- Forward pass: landmarks from frame i tracked forward ---
                    if has_fwd:
                        queries_fwd = lmks_i[:, :2].astype(np.float32)
                        res_fwd = self.run_etap_queries(voxels_t, queries_fwd, iters=iters)
                        coords_fwd = res_fwd.get('coords_predicted')
                        coords_fwd_np = coords_fwd.detach().cpu().numpy() if isinstance(coords_fwd, torch.Tensor) else np.asarray(coords_fwd)

                    # --- Backward pass: landmarks from frame i+1 tracked backward ---
                    if has_bwd:
                        queries_bwd = lmks_next[:, :2].astype(np.float32)
                        voxels_bwd = voxels_t.flip(dims=[1])
                        res_bwd = self.run_etap_queries(voxels_bwd, queries_bwd, iters=iters)
                        coords_bwd = res_bwd.get('coords_predicted')
                        coords_bwd_np = coords_bwd.detach().cpu().numpy() if isinstance(coords_bwd, torch.Tensor) else np.asarray(coords_bwd)
                        # Reverse back to forward temporal order
                        coords_bwd_np = coords_bwd_np[:, ::-1, :, :].copy()

                    # --- Merge forward and backward ---
                    if coords_fwd_np is not None and coords_bwd_np is not None:
                        # Linear blend: alpha=0 at start (trust fwd), alpha=1 at end (trust bwd)
                        alpha = np.linspace(0.0, 1.0, T).reshape(1, T, 1, 1)
                        coords_merged = (1.0 - alpha) * coords_fwd_np + alpha * coords_bwd_np # Linear blend
                        queries_out = queries_fwd
                    elif coords_fwd_np is not None:
                        coords_merged = coords_fwd_np
                        queries_out = queries_fwd
                    else:
                        coords_merged = coords_bwd_np
                        queries_out = queries_bwd

                    # Save per-frame
                    np.savez_compressed(outp, coords=coords_merged, visibility=None,
                                        landmarks=queries_out, t0=t_start, t1=t_end)
                    saved_list.append(outp)

                    # Free GPU
                    try:
                        del voxels_t
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

                    pbar.update(1)
            finally:
                info_bar.close()

        # Index file
        idx_file = tracks_dir / 'per_frame_tracks_index.txt'
        with open(str(idx_file), 'w') as fh:
            for p in saved_list:
                fh.write(str(p) + '\n')
        print('Wrote per-frame track index to', idx_file)

        return saved_list

    # ETAP queries
    def run_etap_queries(self, voxels: torch.Tensor, query_xy: np.ndarray, iters: int = 6):
        """
        Run ETAP tracker: voxels is (1, T, C, H, W) on mixed-event-density-stacks
        query_xy: numpy (N,2) or torch tensor (N,2) of pixel coords; queries also need time index t (int)
        Returns dictionary with predictions and visibility (torch or numpy).
        """
        if not hasattr(self, 'etap_model'):
            raise RuntimeError('ETAP model not loaded.')

        # Build queries: demo expects queries shaped (1, N, 3?) demo used (query_t, x, y)
        # Example: track all points starting at initial time index 0
        if isinstance(query_xy, np.ndarray):
            qxy = torch.from_numpy(query_xy).float().to(self.etap_device)
        else:
            qxy = query_xy.to(self.etap_device).float()
        num_queries = qxy.shape[0]
        query_t = torch.zeros(num_queries, dtype=torch.int64, device=self.etap_device)
        queries = torch.cat([query_t[:, None].to(self.etap_device), qxy], dim=1)[None]  # 1 x N x 3
        with torch.no_grad():
            result = self.etap_model(voxels, queries, iters=iters)
        coords_pred = result['coords_predicted']  # check device / dims
        vis = result.get('vis_predicted', None)
        return {'coords_predicted': coords_pred, 'vis_predicted': vis}
    
    
    def load_events_npz(self, path: Path) -> np.ndarray:
        """Load events .npz with keys x,y,t,p -> returns Nx4 float array (x,y,t_seconds,p)."""
        d = np.load(str(path), allow_pickle=True)
        # prefer explicit keys
        if all(k in d for k in ("x","y","t","p")):
            x = np.asarray(d["x"]).ravel()
            y = np.asarray(d["y"]).ravel()
            t = np.asarray(d["t"]).ravel()
            p = np.asarray(d["p"]).ravel()
            ev = np.stack([x, y, t, p], axis=1).astype(np.float64)
        else:
            # fallback: first array
            arr = np.asarray(d[d.files[0]])
            if arr.ndim >= 2 and arr.shape[1] >= 4:
                ev = arr[:, :4].astype(np.float64)
            else:
                raise RuntimeError("Unexpected .npz contents")
        # normalize timestamps to seconds if they look large (ns/us)
        tmax = ev[:,2].max() if ev.shape[0] else 0
        if tmax > 1e12:
            ev[:,2] /= 1e9
        elif tmax > 1e6:
            ev[:,2] /= 1e9
        elif tmax > 1e3 and tmax < 1e6:
            ev[:,2] /= 1e3
        # sort by time
        ev = ev[np.argsort(ev[:,2])]
        return ev
    def load_events_from_perframe_dir(self, perframe_dir, frame_idx):
        """
        Load events saved by converter.split_and_save_per_frame:
            perframe_dir/frame_{frame_idx:06d}.npz
        Each file contains keys 'x','y','t','p'.
        Returns Nx4 array columns [x,y,t,p].
        """
        p = Path(perframe_dir) / f"frame_{frame_idx:06d}.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        d = np.load(p, allow_pickle=True)
        x = np.asarray(d.get("x", []))
        y = np.asarray(d.get("y", []))
        t = np.asarray(d.get("t", []))
        ppol = np.asarray(d.get("p", []))
        if x.size == 0:
            return np.zeros((0, 4), dtype=float)
        return np.stack([x, y, t, ppol], axis=1).astype(np.float64)
    def load_timestamps(self, path: Union[str, Path]) -> np.ndarray:
        """Load a simple newline-delimited timestamps file and return a 1D numpy array of floats.

        The file should contain one timestamp (in seconds) per line. Empty lines and
        non-numeric lines are ignored.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)
        try:
            arr = np.loadtxt(str(p))
        except Exception:
            # fallback: read lines and parse floats robustly
            vals = []
            with open(str(p), 'r') as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        vals.append(float(ln.split()[0]))
                    except Exception:
                        continue
            arr = np.array(vals, dtype=float)
        if arr.ndim == 0:
            arr = np.atleast_1d(arr)
        arr = np.asarray(arr).ravel()
        arr = np.sort(arr)
        return arr


    # -----------------
    # Reconstruction
    # -----------------
    
    @torch.no_grad()
    def run_reconstruction_models(self, img, lmks_68):
        """
        Run DECA and MICA to get the initial FLAME coefficients
        input:
            - img: image data   numpy  uint8 RGB-channels
            - lmks_68: landmarks numpy [68, 2], the locations are in image scale
        output:
            - recon_dict: a dictionary containing the initial FLAME coefficients
            - shape: shape coefficients [1, D_shape] from MICA
            - exp:   expression coefficients [1, D_exp] from DECA
            - head_pose: head pose [1, 3] from DECA
            - jaw_pose:  jaw pose [1, 3] from DECA
            - tex:  texture coefficients [1, D_tex] from DECA
            - light: light coefficients [1, 9, 3] from DECA
        """
        # run DECA and MICA models
        deca_dict = get_flame_code_from_deca(self.deca, img, self.device)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) # convert RGB to BGR
        shape_code = get_shape_code_from_mica(self.mica, img_bgr, lmks_68, self.device) # [1, 300]
        recon_dict = {}
        # shape coefficients
        recon_dict['shape'] = shape_code[:, :self.NUM_SHAPE_COEFFICIENTS]
        # expression coefficients
        recon_dict['exp'] = np.zeros([1, self.NUM_EXPR_COEFFICIENTS], dtype=np.float32)
        exp_code = deca_dict['exp'].detach().cpu().numpy()[:,:min(50, self.NUM_EXPR_COEFFICIENTS)]
        recon_dict['exp'][:, :min(50, self.NUM_EXPR_COEFFICIENTS)] = exp_code
        # pose coefficients
        pose = deca_dict['pose'].detach().cpu().numpy()[:,:self.NUM_TEX_COEFFICIENTS] # [1, 6] head + jaw pose
        recon_dict['head_pose'] = pose[:,:3] # [1, 3] head pose
        recon_dict['jaw_pose'] =  pose[:,3:] # [1, 3] jaw pose
        # texture coefficients
        recon_dict['tex'] = np.zeros([1, self.NUM_TEX_COEFFICIENTS], dtype=np.float32)
        tex_code = deca_dict['tex'].detach().cpu().numpy()[:,:min(50, self.NUM_TEX_COEFFICIENTS)]
        recon_dict['tex'][:, :min(50, self.NUM_TEX_COEFFICIENTS)] = tex_code
        # SH light coefficients
        recon_dict['light'] = deca_dict['light'].detach().cpu().numpy() # [1, 9, 3]
        return recon_dict

    # ------------------------
    # Representations for ETAP
    # ------------------------
    def convert_events_to_voxels(self, events: np.ndarray, *, height: int, width: int,
                                 num_bins: int, num_events_per_bin: int, mode: str = 'mixed') -> np.ndarray:
        """Convert a set of events into the voxel/grid representation ETAP expects.

        Keep signature small; implementation will follow ETAP's MixedDensityEventStack
        semantics (num_stacks, interpolation, channel overlap, etc.).

        Returns:
            voxels: np.ndarray or torch.Tensor shaped [T, C, H, W] or similar.
        """
        # Prefer existing ETAP converter if loaded
        # build timestamps for a single timestamp at the end of events
        # For convenience we'll create a single tracking timestamp at the last event time
        t_last = float(events[-1, 2]) if len(events) else 0.0
        vox = self.events_to_voxels(events, np.array([t_last]))
        # return numpy array T x C x H x W
        return vox.cpu().numpy()

    def interval_events_to_voxel(self, events_xy_t_p: np.ndarray, t0: float, t1: float,
                                 return_tensor: bool = False) -> Union[np.ndarray, torch.Tensor]:
        """Create a MixedDensityEventStack for the frame interval [t0, t1).

        Demo-aligned behavior: take the last `self.etap_num_events` events before t1.
        Note: we intentionally DO NOT clamp to start at t0 — this keeps history
        across frame boundaries, mirroring how the demo builds stacks.

        Args:
            events_xy_t_p: ndarray (N,4) with columns [x, y, t, p]
            t0: start time (seconds), inclusive (not used for clamping)
            t1: end time (seconds), exclusive
            return_tensor: if True, returns a torch.FloatTensor (C,H,W) on CPU; otherwise numpy array

        Returns:
            ev_repr: mixed-density representation (C, H, W) for the interval.
        """
        if not hasattr(self, 'etap_converter'):
            raise RuntimeError('ETAP converter not loaded. Call load_etap(...) first.')
        if t1 <= t0:
            raise ValueError(f"t1 must be greater than t0 (got t0={t0}, t1={t1})")

        # Extract timestamps and compute slice indices as in the demo
        t = events_xy_t_p[:, 2]
        i_end = int(np.searchsorted(t, t1, side='left'))
        i_start = max(i_end - int(self.etap_num_events), 0)
        ev_slice = events_xy_t_p[i_start:i_end]


        if ev_slice.shape[0] == 0:
            ev_slice = np.zeros((0, 4), dtype=events_xy_t_p.dtype)

        # MixedDensityEventStack expects columns [x, y, t, p]
        ev_repr = self.etap_converter(ev_slice)  # (C,H,W)
        if return_tensor:
            return torch.from_numpy(ev_repr).float()
        return ev_repr
 
    # Postprocess and visualize (reuse demo normalization)
    def normalize_and_expand_channels(self, image: torch.Tensor) -> torch.Tensor:
        '''ETAP Utility for plotting'''
        if not isinstance(image, torch.Tensor):
            raise TypeError('Input must be a torch tensor')
        *batch_dims, height, width = image.shape
        image_flat = image.view(-1, height, width)
        min_val = image_flat.min()
        max_val = image_flat.max()
        range_val = max_val - min_val
        range_val[range_val == 0] = 1
        image_normalized = (image_flat - min_val) / range_val * 255
        image_rgb_flat = image_normalized.to(torch.uint8).unsqueeze(1).repeat(1, 3, 1, 1)
        image_rgb = image_rgb_flat.view(*batch_dims, 3, height, width)
        return image_rgb

   
        """
        Track a sequence of frames using monocular FLAME fitting.
        
        Args:
            frames: List of image frames (numpy arrays, RGB, uint8)
            output_dir: Directory to save tracking results
            photometric_fitting: If True, use photometric fitting; else landmark-only
            batch_size: Number of frames to process in each batch
            realign: Whether to realign faces based on landmarks
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        ############################################
        # Estimate Canonical Shape (and Texture)  #
        ############################################
        shape_code = None
        texture = None
        
        if not photometric_fitting:
            # Landmark-only mode: average shape from first few frames
            print('>>> Estimating canonical shape code (landmark-only mode)')
            MAX_SAMPLE_SIZE = 3
            frames_subset = frames[:MAX_SAMPLE_SIZE]
            
            with torch.no_grad():
                mean_shape_code = np.zeros([1, self.NUM_SHAPE_COEFFICIENTS], dtype=np.float32)
                counter = 0
                for i in range(len(frames_subset)):
                    img = frames_subset[i]
                    in_dict = self.prepare_intermediate_data_from_image(img, realign=realign)
                    if in_dict is not None:
                        mean_shape_code += in_dict['shape']
                        counter += 1
                        print(f"  Frame {i}: shape code extracted")
                
                if counter == 0:
                    print("ERROR: Could not extract shape from any frames")
                    shape_code = None
                else:
                    mean_shape_code /= counter
                    shape_code = mean_shape_code
                    print(f"  Canonical shape estimated from {counter} frames")
        else:
            # Photometric mode: sample frames across sequence
            print('>>> Estimating canonical shape code and texture (photometric mode)')
            batch_size_canonical = min(batch_size, len(frames))
            frame_indices = np.linspace(0, len(frames) - 1, batch_size_canonical, dtype=int)
            frames_subset = [frames[i] for i in frame_indices]
            
            batch_ret_dict, batch_valid_indices = self.run(
                img=frames_subset, 
                realign=realign,
                photometric_fitting=photometric_fitting,
                shape_code=None, 
                texture=None,
                temporal_smoothing=False, 
                estimate_canonical=True
            )
            
            if batch_ret_dict is not None:
                # Save texture map
                if 'texture' in batch_ret_dict.keys():
                    texture_save_path = output_dir / 'texture.png'
                    if not texture_save_path.exists():
                        img_texture = (np.transpose(batch_ret_dict['texture'][0], (1, 2, 0)) * 255).clip(0, 255).astype(np.uint8)
                        cv2.imwrite(str(texture_save_path), cv2.cvtColor(img_texture, cv2.COLOR_RGB2BGR))
                        print(f"  Saved texture to {texture_save_path}")
                    texture = np.copy(batch_ret_dict['texture'][:1])
                    del batch_ret_dict['texture']
                
                shape_code = batch_ret_dict['shape'][:1]
                print(f"  Canonical shape and texture estimated")
            else:
                print("ERROR: Canonical estimation failed")
                return
        
        if shape_code is None:
            print("ERROR: Cannot proceed without canonical shape")
            return
        
        #######################
        # Track All Frames    #
        #######################
        print(f'>>> Tracking {len(frames)} frames in batches of {batch_size}')
        
        # Calculate total batches for progress bar
        total_batches = (len(frames) + batch_size - 1) // batch_size
        
       
        pbar = tqdm(total=total_batches, desc="Batch progress", unit="batch")
        
        i = 0
        total_steps = len(frames)
        batch_idx = 0
        
        while i < total_steps:
            batch_frames = frames[i : i + batch_size]
            
            # Fit on the current batch
            batch_ret_dict, batch_valid_indices = self.run(
                img=batch_frames, 
                realign=realign,
                photometric_fitting=photometric_fitting,
                shape_code=shape_code, 
                texture=texture,
                temporal_smoothing=True
            )
            
            if batch_ret_dict is None:
                pbar.write(f"  Batch {batch_idx}/{total_batches}: Failed")
                i += batch_size
                batch_idx += 1
                pbar.update(1)
                continue
            
            # Remove texture to save disk space
            if 'texture' in batch_ret_dict.keys():
                del batch_ret_dict['texture']
            
            # Save tracking results for each frame
            for j, idx in enumerate(batch_valid_indices):
                fid = i + idx
                
                # Extract single-frame result
                ret_dict = {}
                for key in batch_ret_dict:
                    ret_dict[key] = batch_ret_dict[key][j:j+1]
                
                # Save parameters
                save_file_path = output_dir / f'{fid:06d}.npz'
                np.savez_compressed(save_file_path, **ret_dict)
                
                # Create visualization
                with torch.no_grad():
                    img = ret_dict['img'][0]
                    result_img = np.zeros([256, 3*256, 3], dtype=np.uint8)
                    
                    # GT image
                    gt_img = cv2.resize(np.asarray(img), (256, 256))
                    gt_img = np.clip(np.array(gt_img, dtype=np.uint8), 0, 255)
                    gt_img = cv2.cvtColor(gt_img, cv2.COLOR_RGB2BGR)
                    result_img[:, :256, :] = gt_img
                    
                    # Rendered shape with landmarks
                    rendered = np.clip(cv2.resize(ret_dict['img_rendered'][0], (256, 256)), 0, 255)
                    rendered = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
                    result_img[:, 256:256*2, :] = rendered
                    
                    # Rendered mesh
                    if 'mesh_rendered' in ret_dict:
                        rendered_mesh = np.clip(cv2.resize(ret_dict['mesh_rendered'][0], (256, 256)), 0, 255)
                    else:
                        rendered_mesh = np.clip(cv2.resize(ret_dict['shape_rendered'][0], (256, 256)), 0, 255)
                    rendered_mesh = cv2.cvtColor(rendered_mesh, cv2.COLOR_RGB2BGR)
                    result_img[:, 256*2:256*3, :] = rendered_mesh
                    
                    cv2.imwrite(str(output_dir / f'{fid:06d}_compare.jpg'), result_img)
            
            # Update progress bar with batch info
            pbar.set_postfix_str(f"Frames {i}-{min(i + batch_size, total_steps)-1}")
            pbar.update(1)
            
            i += batch_size
            batch_idx += 1
        
        pbar.close()
        print(f'>>> Tracking complete. Results saved to {output_dir}')

    # --------------------------------------------
    # Video Tracking with Intermediates (EFT CORE)
    # --------------------------------------------
    def track_video_sequence_with_intermediates(
        self,
        frames: List[np.ndarray],
        output_dir: Union[str, Path],
        spline_cache_path: Union[str, Path],
        num_intermediates: int = 50,
        photometric_fitting: bool = True,
        realign: bool = True,
        use_wandb: bool = True,
        wandb_project: str = "EFT-tracking",
        wandb_run_name: Optional[str] = None,
        keyframe_stride: int = 1,
        events_data: Optional[Dict[str, np.ndarray]] = None,
        cm_weight: float = 0.0,
        cm_mode: str = '3d',
        cm_only_frames: Optional[set] = None,
        cm_no_reg: bool = False,
        cm_patch: bool = False,
        extra_tags: Optional[list] = None,
        exp_prior_lambda: float = 0.0,
    ) -> None:
        """
        Track frames with intermediate optimizations between keyframes.

        For each keyframe (every Nth frame based on keyframe_stride):
          1. Fit on keyframe → get params
          2. Fit intermediates between this keyframe and next
          3. Initialize each intermediate from interpolated keyframe params

        Args:
            frames: List of image frames (numpy arrays, RGB, uint8)
            output_dir: Directory to save tracking results
            num_intermediates: Number of intermediate fits per keyframe pair (default: 50)
            photometric_fitting: If True, use photometric fitting; else landmark-only
            realign: Whether to realign faces based on landmarks
            use_wandb: If True, log metrics to Weights & Biases
            wandb_project: W&B project name
            wandb_run_name: Optional run name (auto-generated if None)
            spline_cache_path: Path to precomputed spline cache (from preprocess.py)
            keyframe_stride: Only fit every Nth frame as keyframe (default: 1, i.e., every frame)
            events_data: Optional dict with keys 'x', 'y', 't', 'p' (numpy arrays).
                         Timestamps in nanoseconds. Required for contrast maximisation loss.
            cm_weight: Weight for contrast maximisation loss (0 = disabled). Start with 0.001-0.01.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize wandb with comprehensive config
        import time as time_module
        import random
        pass_start_time = time_module.time()

        # Generate fun run name if not provided
        if wandb_run_name is None:
            adjectives = [
                "beautiful", "ugly", "weird", "messy", "crispy", "chunky",
                "fuzzy", "sparkly", "grumpy", "sleepy", "funky", "spicy",
                "crunchy", "wobbly", "squishy", "bouncy", "snappy", "zesty",
                "gloomy", "perky", "quirky", "snazzy", "wacky", "dizzy",
                "fluffy", "rusty", "dusty", "shiny", "melty", "crusty"
            ]
            run_id = random.randint(1000, 9999)
            # output_dir is .../Subject/output-name/flame_fitting — go up 2 levels for subject
            subject = Path(output_dir).parent.parent.name
            cm_tag = f"-cm{cm_mode}{cm_weight}" if cm_weight > 0 else ""
            only_tag = "-cmonly" if cm_only_frames else ""
            noreg_tag = "-noreg" if cm_no_reg else ""
            stride_tag = f"-s{keyframe_stride}"
            wandb_run_name = f"{subject}{stride_tag}{cm_tag}{only_tag}{noreg_tag}-{run_id}"

        # Extract subject for config
        subject = Path(output_dir).parent.parent.name

        run_config = {
            "subject": subject,
            "method": "EFT",
            "cm_no_reg": cm_no_reg,
            "num_frames": len(frames),
            "num_intermediates": num_intermediates,
            "keyframe_stride": keyframe_stride,
            "photometric_fitting": photometric_fitting,
            "realign": realign,
            "output_dir": str(output_dir),
            "num_shape_coefficients": self.NUM_SHAPE_COEFFICIENTS,
            "num_expression_coefficients": self.NUM_EXPR_COEFFICIENTS,
            "num_texture_coefficients": self.NUM_TEX_COEFFICIENTS,
            "cm_weight": cm_weight,
            "cm_enabled": cm_weight > 0,
            "cm_mode": cm_mode,
            "cm_only_frames": sorted(cm_only_frames) if cm_only_frames else None,
        }
        # Group: all conditions for the same subject together (baseline / cm2d / cm3d)
        wandb_group = subject
        _tags = [subject, cm_mode if cm_weight > 0 else "baseline",
                 f"cm{cm_weight}" if cm_weight > 0 else "no-cm",
                 f"stride-{keyframe_stride}", "method:EFT"]
        if cm_only_frames:
            _tags.append("cm-only")
        if extra_tags:
            _tags.extend(extra_tags)
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            group=wandb_group,
            tags=_tags,
            config=run_config,
        )
        print(f">>> wandb run: {wandb_run_name}")
        
        # Estimate Canonical Shape (and Texture)  
        #
        shape_code = None
        texture = None
        
        if not photometric_fitting: # Average the first 3 frames to get the face average on LMK
            # Landmark-only mode
            print('>>> Estimating canonical shape code (landmark-only mode)')
            MAX_SAMPLE_SIZE = 3
            frames_subset = frames[:MAX_SAMPLE_SIZE]
            
            with torch.no_grad():
                mean_shape_code = np.zeros([1, self.NUM_SHAPE_COEFFICIENTS], dtype=np.float32)
                counter = 0
                for i in range(len(frames_subset)):
                    img = frames_subset[i]
                    in_dict = self.prepare_intermediate_data_from_image(img, realign=realign)
                    if in_dict is not None:
                        mean_shape_code += in_dict['shape']
                        counter += 1
                
                if counter == 0:
                    print("ERROR: Could not extract shape from any frames")
                    return
                else:
                    mean_shape_code /= counter
                    shape_code = mean_shape_code
                    print(f"  Canonical shape estimated from {counter} frames")
                    wandb.log({
                        "canonical_shape/frames_used": counter,
                        "canonical_shape/magnitude": float(np.linalg.norm(mean_shape_code)),
                    }, commit=False)  # Don't increment step - let Pass 1 manage steps
        else: # Photometric mode average 8 sampled faces to get canonical shape and texture
            print('>>> Estimating canonical shape code and texture (photometric mode)')
            batch_size_canonical = min(8, len(frames))
            frame_indices = np.linspace(0, len(frames) - 1, batch_size_canonical, dtype=int)
            frames_subset = [frames[i] for i in frame_indices]

            batch_ret_dict, batch_valid_indices = self.run(
                img=frames_subset,
                realign=realign,
                photometric_fitting=photometric_fitting,
                shape_code=None,
                texture=None,
                temporal_smoothing=False,
                estimate_canonical=True
            )

            if batch_ret_dict is not None:
                if 'texture' in batch_ret_dict.keys():
                    texture_save_path = output_dir / 'texture.png'
                    if not texture_save_path.exists():
                        img_texture = (np.transpose(batch_ret_dict['texture'][0], (1, 2, 0)) * 255).clip(0, 255).astype(np.uint8)
                        cv2.imwrite(str(texture_save_path), cv2.cvtColor(img_texture, cv2.COLOR_RGB2BGR))
                    texture = np.copy(batch_ret_dict['texture'][:1])
                    del batch_ret_dict['texture']

                shape_code = batch_ret_dict['shape'][:1]
                print(f"  Canonical shape and texture estimated")
                wandb.log({
                    "canonical_shape/frames_used": batch_size_canonical,
                    "canonical_shape/magnitude": float(np.linalg.norm(shape_code)),
                    "canonical_texture/available": True,
                }, commit=False)  # Don't increment step - let Pass 1 manage steps
            else:
                print("ERROR: Canonical estimation failed")
                return
        
        if shape_code is None: # SOME FAILURE NO FACE NO LANDMARK 
            print("ERROR: Cannot proceed without canonical shape")
            return
        
        ############################################
        # Load Precomputed Splines + MediaPipe     #
        ############################################
        

        # Validate precomputed spline cache
        spline_cache_path = Path(spline_cache_path)
        if not spline_cache_path.exists():
            raise FileNotFoundError(
                f"Precomputed spline cache not found: {spline_cache_path}\n"
                f"Run preprocess.py first."
            )

        with open(spline_cache_path, 'rb') as f:
            cache = pickle.load(f)
        interpolators = cache['interpolators']
        print(f'\n>>> Loaded {len(interpolators)} precomputed spline interpolators')

        num_frames = len(frames)
        t_min = 0.0
        t_max = float(num_frames - 1)

        def get_interpolated_landmarks(time: float) -> np.ndarray:
            return _get_interpolated_landmarks_from_splines(interpolators, time, t_min, t_max)

        # --- Contrast Maximisation setup ---
        use_cm = cm_weight > 0 and events_data is not None
        if use_cm:
            fps = 30.0  # assumed frame rate
            frame_period_ns = int(1e9 / fps)
            ev_t_min = int(events_data['t'].min())
            # Pre-convert events to torch tensor (keep on CPU, move per-batch)
            _ev_all = np.stack([
                events_data['x'].astype(np.float64),
                events_data['y'].astype(np.float64),
                events_data['t'].astype(np.float64),
                events_data['p'].astype(np.float64),
            ], axis=1)  # [N, 4]
            # Image resolution for event coordinate scaling
            cm_img_H, cm_img_W = frames[0].shape[:2]
            print(f"  CM enabled: weight={cm_weight} mode={cm_mode}, {len(_ev_all):,} events, "
                  f"img {cm_img_W}x{cm_img_H} -> {self.H}x{self.H}")
        elif cm_weight > 0 and events_data is None:
            print("  WARNING: cm_weight > 0 but no events_data provided, CM disabled")
            use_cm = False

        # Detect MediaPipe on each frame to identify reliable vs failed frames
        print(f'>>> Running MediaPipe detection on {num_frames} frames...')
        landmarks_dict = {}
        mediapipe_frames = set()

        for i, frame in enumerate(tqdm(frames, desc="MediaPipe detection")):
            lmks, _ = self.mediapipe_face_detection(frame)
            if lmks is not None:
                landmarks_dict[i] = lmks
                mediapipe_frames.add(i)
            else:
                # Use spline-interpolated landmarks for non-MediaPipe frames
                landmarks_dict[i] = get_interpolated_landmarks(float(i))

        failed_mp = num_frames - len(mediapipe_frames)
        print(f'  MediaPipe: {len(mediapipe_frames)}/{num_frames} OK, {failed_mp} using spline fallback')
        wandb.log({
            "mediapipe_detection/total_frames": num_frames,
            "mediapipe_detection/successful": len(mediapipe_frames),
            "mediapipe_detection/failed": failed_mp,
            "mediapipe_detection/success_rate": len(mediapipe_frames) / num_frames if num_frames > 0 else 0,
        }, commit=False)  # Don't increment step - let Pass 1 manage steps

        #####################################
        # PASS 1: Fit Keyframes             #
        #####################################
        # Determine keyframe indices based on stride
        keyframe_indices = list(range(0, len(frames), keyframe_stride))
        # Ensure last frame is always a keyframe
        if keyframe_indices[-1] != len(frames) - 1:
            keyframe_indices.append(len(frames) - 1)
        keyframe_set = set(keyframe_indices)

        if keyframe_stride > 1:
            print(f'\n>>> PASS 1: Fitting {len(keyframe_indices)} keyframes (stride={keyframe_stride})...')
        else:
            print(f'\n>>> PASS 1: Fitting {len(frames)} frames...')

        frame_results = {}
        frame_cameras = {}
        failed_frames = []

        # Check cache and identify which keyframes need fitting
        frames_to_fit = []
        frames_cached = []
        for i in keyframe_indices:
            if (output_dir / f'frame_{i:03d}_fit_000.npz').exists():
                frames_cached.append(i)
            else:
                frames_to_fit.append(i)

        if frames_cached and not realign:
            print(f"  WARNING: {len(frames_cached)} cached keyframes exist with realign=True. "
                  f"Running with --no-realign uses a different coordinate space. "
                  f"Use --refit-range or a new --output-name to start fresh.")

        if len(frames_to_fit) == 0:
            print(f"  All {len(keyframe_indices)} keyframes cached, loading...")
        elif len(frames_cached) == 0:
            print(f"  Fitting all {len(keyframe_indices)} keyframes...")
        else:
            print(f"  Fitting {len(frames_to_fit)} keyframes: {frames_to_fit}")
            print(f"  Loading {len(frames_cached)} cached keyframes...")

        # Use tqdm only for keyframes that need fitting, but still iterate all for loading
        fitting_pbar = tqdm(total=len(frames_to_fit), desc="Fitting keyframes", unit="frame") if frames_to_fit else None

        for frame_idx in keyframe_indices:
            frame_img = frames[frame_idx]
            save_path = output_dir / f'frame_{frame_idx:03d}_fit_000.npz'

            if save_path.exists():
                cached_data = np.load(save_path, allow_pickle=True)
                frame_params = {key: cached_data[key] for key in cached_data.files}
                frame_results[frame_idx] = frame_params
                frame_cam = frame_params['cam']
                frame_fov = float(frame_params['fov'][0])
                euler_rotation = torch.from_numpy(frame_cam[:, :3]).float()
                rotation_vector = euler_angles_to_rotation_vector(euler_rotation).numpy()
                camera_pose_rotvec = np.concatenate([rotation_vector, frame_cam[:, 3:]], axis=1)
                frame_cameras[frame_idx] = (camera_pose_rotvec, frame_fov)
                continue

            frame_ret_dict, frame_valid_indices = self.run(
                img=[frame_img],
                realign=realign,
                photometric_fitting=photometric_fitting,
                shape_code=shape_code,
                texture=texture,
                temporal_smoothing=False
            )

            if frame_ret_dict is None or (isinstance(frame_valid_indices, list) and len(frame_valid_indices) == 0):
                failed_frames.append(frame_idx)
                if fitting_pbar:
                    fitting_pbar.update(1)
                continue

            frame_params = {}
            for key in frame_ret_dict:
                if key == 'loss_history':
                    frame_params[key] = frame_ret_dict[key]
                else:
                    frame_params[key] = frame_ret_dict[key][0:1]

            np.savez_compressed(save_path, **frame_params)
            kf_seq_idx = keyframe_indices.index(frame_idx) if frame_idx in keyframe_indices else frame_idx
            global_idx = kf_seq_idx * (num_intermediates + 1)
            self._save_visualization(frame_params, output_dir, f'frame_{frame_idx:03d}_fit_000_compare.jpg', global_frame_idx=global_idx)
            frame_results[frame_idx] = frame_params
            frame_cam = frame_params['cam']
            frame_fov = float(frame_params['fov'][0])
            euler_rotation = torch.from_numpy(frame_cam[:, :3]).float()
            rotation_vector = euler_angles_to_rotation_vector(euler_rotation).numpy()
            camera_pose_rotvec = np.concatenate([rotation_vector, frame_cam[:, 3:]], axis=1)
            frame_cameras[frame_idx] = (camera_pose_rotvec, frame_fov)

            # Log frame-level metrics (use clean names that chart well)
            if 'loss_history' in frame_params and len(frame_params['loss_history']) > 0:
                final_loss = frame_params['loss_history'][-1]
                log_dict = {
                    "pass1/loss_total": final_loss['total'],
                    "pass1/loss_facial": final_loss.get('facial', final_loss.get('lmks', 0)),
                    "pass1/loss_eyes": final_loss.get('eyes', 0),
                }
                if 'facial_error_pixels' in final_loss:
                    log_dict["pass1/facial_error_px"] = final_loss['facial_error_pixels']
                if 'eyes_error_pixels' in final_loss:
                    log_dict["pass1/eyes_error_px"] = final_loss['eyes_error_pixels']

                # FLAME coefficients - track across video
                hp = frame_params['head_pose'].flatten()
                log_dict["flame/head_pose_x"] = float(hp[0])  # pitch
                log_dict["flame/head_pose_y"] = float(hp[1])  # yaw
                log_dict["flame/head_pose_z"] = float(hp[2])  # roll
                log_dict["flame/head_pose_mag"] = float(np.linalg.norm(hp))

                jp = frame_params['jaw_pose'].flatten()
                log_dict["flame/jaw_pose_mag"] = float(np.linalg.norm(jp))
                log_dict["flame/jaw_open"] = float(jp[0])  # primary jaw rotation

                exp = frame_params['exp'].flatten()
                log_dict["flame/exp_mag"] = float(np.linalg.norm(exp))
                # Top 5 expression components (most significant)
                for i in range(min(5, len(exp))):
                    log_dict[f"flame/exp_{i}"] = float(exp[i])

                # Camera pose
                cam = frame_params['cam'].flatten()
                log_dict["flame/cam_rot_mag"] = float(np.linalg.norm(cam[:3]))
                log_dict["flame/cam_trans_z"] = float(cam[5]) if len(cam) > 5 else 0  # depth

                wandb.log(log_dict, step=frame_idx)

            if fitting_pbar:
                fitting_pbar.update(1)

        if fitting_pbar:
            fitting_pbar.close()

        if failed_frames:
            print(f'  {len(failed_frames)} frames where MediaPipe failed: {failed_frames}')
            print(f'  Initialising from DECA...')
            sorted_good = sorted(frame_results.keys())

            interp_only_keys = ['cam', 'fov', 'shape']
            deca_keys = ['exp', 'jaw_pose', 'tex', 'light']  # Expression/jaw from DECA (not head_pose)
            # Skip rendered outputs - these will be regenerated fresh
            skip_keys = ['img', 'img_rendered', 'shape_rendered', 'mesh_rendered', 'img_aligned',
                         'parsing', 'parsing_aligned', 'lmks_68', 'lmks_ears', 'lmks_eyes', 'blendshape_scores',
                         'head_pose']  # head_pose handled specially - DECA rotation added to camera

            for fidx in failed_frames:
                frame_img = frames[fidx]
                try:
                    deca_dict = get_flame_code_from_deca(self.deca, frame_img, self.device)
                    deca_exp = np.zeros([1, self.NUM_EXPR_COEFFICIENTS], dtype=np.float32)
                    exp_code = deca_dict['exp'].detach().cpu().numpy()[:, :min(50, self.NUM_EXPR_COEFFICIENTS)]
                    deca_exp[:, :min(50, self.NUM_EXPR_COEFFICIENTS)] = exp_code
                    pose = deca_dict['pose'].detach().cpu().numpy()
                    deca_tex = np.zeros([1, self.NUM_TEX_COEFFICIENTS], dtype=np.float32)
                    tex_code = deca_dict['tex'].detach().cpu().numpy()[:, :min(50, self.NUM_TEX_COEFFICIENTS)]
                    deca_tex[:, :min(50, self.NUM_TEX_COEFFICIENTS)] = tex_code
                    deca_estimates = {
                        'exp': deca_exp,
                        'head_pose': pose[:, :3],
                        'jaw_pose': pose[:, 3:6],
                        'tex': deca_tex,
                        'light': deca_dict['light'].detach().cpu().numpy(),
                    }
                    has_deca = True
                except Exception as e:
                    print(f"    Frame {fidx}: DECA failed ({e})")
                    deca_estimates = {}
                    has_deca = False

                prev_good = max((g for g in sorted_good if g < fidx), default=None)
                next_good = min((g for g in sorted_good if g > fidx), default=None)

                if prev_good is not None and next_good is not None:
                    alpha = (fidx - prev_good) / (next_good - prev_good)
                    interp_params = {}
                    for key in frame_results[prev_good]:
                        if key in skip_keys:
                            continue  # Skip rendered outputs - will be regenerated
                        elif key == 'loss_history':
                            interp_params[key] = []
                        elif key in deca_keys and has_deca:
                            interp_params[key] = deca_estimates[key]
                        elif key in interp_only_keys:
                            interp_params[key] = (
                                frame_results[prev_good][key] * (1 - alpha) +
                                frame_results[next_good][key] * alpha
                            )
                        else:
                            try:
                                interp_params[key] = (
                                    frame_results[prev_good][key] * (1 - alpha) +
                                    frame_results[next_good][key] * alpha
                                )
                            except Exception:
                                interp_params[key] = frame_results[prev_good][key]
                    print(f"    Frame {fidx}: DECA params, cam/shape lerp from {prev_good}<->{next_good}")
                elif prev_good is not None or next_good is not None:
                    ref_idx = prev_good if prev_good is not None else next_good
                    ref = frame_results[ref_idx]
                    # Copy only FLAME params, skip rendered outputs
                    interp_params = {k: v.copy() if hasattr(v, 'copy') else v
                                     for k, v in ref.items() if k not in skip_keys}
                    interp_params['loss_history'] = []
                    if has_deca:
                        for key in deca_keys:
                            interp_params[key] = deca_estimates[key]
                    print(f"    Frame {fidx}: DECA params, cam/shape from frame {ref_idx}")
                else:
                    if not has_deca:
                        print(f"    Frame {fidx}: skipped (no DECA, no neighbours)")
                        continue
                    interp_params = {
                        'exp': deca_estimates['exp'],
                        'head_pose': deca_estimates['head_pose'],
                        'jaw_pose': deca_estimates['jaw_pose'],
                        'tex': deca_estimates['tex'],
                        'light': deca_estimates['light'],
                        'shape': shape_code,
                        'loss_history': [],
                    }
                    print(f"    Frame {fidx}: DECA only (no neighbours)")

                # Add DECA's head rotation to the interpolated camera rotation
                # MediaPipe frames have head_pose=[0,0,0] with rotation in cam
                # DECA detects head rotation - we add it to cam to match the convention
                if has_deca and 'cam' in interp_params:
                    deca_head_rot = deca_estimates['head_pose']  # [1, 3] - DECA detected rotation
                    interp_params['cam'][:, :3] += deca_head_rot  # Add to camera rotation
                    interp_params['head_pose'] = np.zeros([1, 3], dtype=np.float32)  # Keep head_pose at 0
                    print(f"      Added DECA head rotation to cam: {np.rad2deg(deca_head_rot.flatten())}")
                elif 'cam' in interp_params:
                    # No DECA - just set head_pose to zero
                    interp_params['head_pose'] = np.zeros([1, 3], dtype=np.float32)

                # Render FLAME with these params to get visualization + rendered outputs
                if 'cam' in interp_params and 'fov' in interp_params:
                    rendered_dict = self._render_from_params(interp_params, frame_img)
                    # Merge rendered outputs back into interp_params
                    for rk in ('img', 'img_rendered', 'shape_rendered', 'mesh_rendered', 'K'):
                        interp_params[rk] = rendered_dict[rk]

                save_path = output_dir / f'frame_{fidx:03d}_fit_000.npz'
                np.savez_compressed(save_path, **interp_params)
                global_idx = fidx * (num_intermediates + 1)
                self._save_visualization(interp_params, output_dir, f'frame_{fidx:03d}_fit_000_compare.jpg', global_frame_idx=global_idx)
                frame_results[fidx] = interp_params
                if 'cam' in interp_params:
                    frame_cam = interp_params['cam']
                    frame_fov = float(interp_params['fov'][0])
                    euler_rotation = torch.from_numpy(frame_cam[:, :3]).float()
                    rotation_vector = euler_angles_to_rotation_vector(euler_rotation).numpy()
                    camera_pose_rotvec = np.concatenate([rotation_vector, frame_cam[:, 3:]], axis=1)
                    frame_cameras[fidx] = (camera_pose_rotvec, frame_fov)

        print(f'  Pass 1 complete: {len(frame_results)}/{len(frames)} frames')

        # Log PASS 1 summary
        if frame_results:
            losses = []
            facial_errs = []
            eye_errs = []
            for params in frame_results.values():
                if 'loss_history' in params and len(params['loss_history']) > 0:
                    final = params['loss_history'][-1]
                    losses.append(final['total'])
                    if 'facial_error_pixels' in final:
                        facial_errs.append(final['facial_error_pixels'])
                    if 'eyes_error_pixels' in final:
                        eye_errs.append(final['eyes_error_pixels'])

            wandb.log({
                "pass1_summary/frames_fitted": len(frame_results),
                "pass1_summary/frames_failed": len(frames) - len(frame_results),
                "pass1_summary/avg_loss": float(np.mean(losses)) if losses else 0,
                "pass1_summary/max_loss": float(np.max(losses)) if losses else 0,
                "pass1_summary/min_loss": float(np.min(losses)) if losses else 0,
                "pass1_summary/avg_facial_error_px": float(np.mean(facial_errs)) if facial_errs else 0,
                "pass1_summary/avg_eye_error_px": float(np.mean(eye_errs)) if eye_errs else 0,
            }, step=len(frames))

        #####################################
        # PASS 2: Fit Intermediates         #
        #####################################
        failed_set = set(failed_frames)
        sorted_frame_indices = sorted(frame_results.keys())

        # Identify which intervals need fitting (check cache + if keyframes were refit)
        intervals_to_fit = []
        intervals_cached = []
        refit_frame_set = set(frames_to_fit)  # Frames that were just fit in Pass 1

        for i, frame_idx in enumerate(sorted_frame_indices[:-1]):
            next_frame_idx = sorted_frame_indices[i + 1]

            # Check if all intermediates for this interval are cached
            all_cached = all(
                (output_dir / f'frame_{frame_idx:03d}_intermediate_{j:03d}.npz').exists()
                for j in range(1, num_intermediates + 1)
            )

            # Need to refit if: not cached OR either flanking frame was just refit
            needs_refit = (not all_cached) or (frame_idx in refit_frame_set) or (next_frame_idx in refit_frame_set)

            if needs_refit:
                intervals_to_fit.append((frame_idx, next_frame_idx))
            else:
                intervals_cached.append((frame_idx, next_frame_idx))

        intervals_to_fit_set = set(intervals_to_fit)  # For fast lookup
        total_to_fit = len(intervals_to_fit) * num_intermediates
        total_cached = len(intervals_cached) * num_intermediates

        print(f'\n>>> PASS 2: Intermediates ({num_intermediates} per interval)')
        if total_to_fit == 0:
            print(f"  All {total_cached} intermediates cached, skipping...")
        elif total_cached == 0:
            print(f"  Fitting {total_to_fit} intermediates ({len(intervals_to_fit)} intervals)...")
        else:
            print(f"  Fitting {total_to_fit} intermediates ({len(intervals_to_fit)} intervals)")
            print(f"  Skipping {total_cached} cached intermediates ({len(intervals_cached)} intervals)")

        fitting_pbar = tqdm(total=total_to_fit, desc="Fitting intermediates", unit="inter") if total_to_fit > 0 else None
        prev_mode = None
        max_pass2_step = len(frames) + 1 if use_wandb else None
        count_failed_itner = 0

        # Track metrics for summary
        pass2_losses = []
        pass2_facial_errors = []
        pass2_eye_errors = []
        pass2_head_pose_offsets = []
        pass2_cm_variances = []

        # Sample a few intermediates for iteration-level loss curves
        sampled_loss_curves = {}  # {label: loss_history}
        sample_every_n_intervals = max(1, len(intervals_to_fit) // 5)  # ~5 samples
        intervals_sampled = 0

        def _lerp_params(a_params, b_params, alpha):
            p = {}
            for key in a_params:
                if key == 'loss_history':
                    p[key] = []
                else:
                    try:
                        p[key] = a_params[key] * (1 - alpha) + b_params[key] * alpha
                    except Exception:
                        p[key] = a_params[key]
            return p

        _prev_exp = None  # for param_velocity metric across intermediates

        for i, frame_idx in enumerate(sorted_frame_indices[:-1]):
            next_frame_idx = sorted_frame_indices[i + 1]

            # Skip cached intervals
            if (frame_idx, next_frame_idx) not in intervals_to_fit_set:
                continue

            if frame_idx not in frame_cameras or next_frame_idx not in frame_cameras:
                if fitting_pbar:
                    fitting_pbar.update(num_intermediates)
                continue

            cam_A, fov_A = frame_cameras[frame_idx]
            cam_B, fov_B = frame_cameras[next_frame_idx]
            frame_A_params = frame_results[frame_idx]
            frame_B_params = frame_results[next_frame_idx]

            # Determine mode: if either frame failed MediaPipe, then the ETAP/spline landmarks
            # are unreliable so we just lerp between the DECA-initialised frame params.
            use_spline_fitting = (frame_idx not in failed_set and next_frame_idx not in failed_set)
            # If landmarks failed but events are available, use CM-only fitting instead of blind lerp
            use_cm_occlusion = (not use_spline_fitting and use_cm)

            if use_spline_fitting:
                # Need base_in_dict for spline landmark fitting
                frame_img = frames[frame_idx]
                base_in_dict = self.prepare_intermediate_data_from_image(frame_img, realign=realign)
                if base_in_dict is None:
                    # Shouldn't happen since MediaPipe worked on this frame, but handle gracefully
                    use_spline_fitting = False

            # Compute alignment homography for event coordinate transform.
            # When realign=True, events must be transformed from original image space
            # into the aligned (cropped/rotated) space where FLAME fitting occurs.
            alignment_M, alignment_scale = None, None
            if use_spline_fitting and use_cm and realign and base_in_dict is not None:
                align_lmks = base_in_dict.get('_align_lmks_68')
                if align_lmks is not None:
                    alignment_M, alignment_scale = compute_alignment_homography(
                        align_lmks, frames[frame_idx].shape[:2],
                        output_size=self.H, transform_size=1024,
                        standard='tracking'
                    )

            if use_cm_occlusion:
                # Occluded interval: MediaPipe failed but events available.
                # Prepare a minimal in_dict from the image (MediaPipe may fail, that's ok —
                # we won't use the landmarks, only the image/camera context).
                frame_img = frames[frame_idx]
                base_in_dict_occl = self.prepare_intermediate_data_from_image(frame_img, realign=False)
                if base_in_dict_occl is None:
                    use_cm_occlusion = False  # can't even get image context, fall back to lerp

            if use_spline_fitting != prev_mode and fitting_pbar:
                mode_str = "ETAP + spline fitting" if use_spline_fitting else "DECA lerp"
                fitting_pbar.write(f"  Interval {frame_idx}->{next_frame_idx}: {mode_str}")
            prev_mode = use_spline_fitting

            for inter_idx in range(1, num_intermediates + 1):
                alpha = inter_idx / (num_intermediates + 1) # fractional timestamp
                inter_t = frame_idx + alpha * (next_frame_idx - frame_idx)

                interp_camera = cam_A * (1 - alpha) + cam_B * alpha
                interp_fov = fov_A * (1 - alpha) + fov_B * alpha

                # Interpolate FLAME params between flanking frames
                interp_flame_params = {}
                for key in ['shape', 'exp', 'head_pose', 'neck_pose', 'jaw_pose', 'eye_pose', 'tex', 'light']:
                    if key in frame_A_params and key in frame_B_params:
                        interp_flame_params[key] = frame_A_params[key] * (1 - alpha) + frame_B_params[key] * alpha
                    elif key in frame_A_params:
                        interp_flame_params[key] = frame_A_params[key]

                if use_spline_fitting:
                    # ETAP + spline mode: fit expression/jaw/eyes against spline landmarks
                    # GET LANDMARK POS AT TIME
                    interp_lmks = get_interpolated_landmarks(inter_t)

                    inter_in_dict = self.prepare_intermediate_data_with_spline_landmarks(
                        base_in_dict=base_in_dict,
                        spline_lmks_478=interp_lmks, # LANDMARKS in original image coords
                        prev_ret_dict=interp_flame_params, # PRIOR INTERP BETWEEN i and i+1!
                        original_img_shape=frame_img.shape[:2]  # (H, W) of original image
                    )

                    # Prepare CM event data for this intermediate
                    cm_events_tensor = None
                    if use_cm:
                        # Compute event time window for this intermediate
                        t_inter_ns = ev_t_min + inter_t * frame_period_ns
                        # Use half-interval around this timestamp, scaled by stride
                        half_dt = keyframe_stride * frame_period_ns / (2 * (num_intermediates + 1))
                        t_lo = t_inter_ns - half_dt
                        t_hi = t_inter_ns + half_dt
                        ev_mask = (_ev_all[:, 2] >= t_lo) & (_ev_all[:, 2] < t_hi)
                        if ev_mask.sum() > 100:  # need enough events
                            ev_slice = _ev_all[ev_mask].copy()
                            if realign and alignment_M is not None:
                                # Transform events through alignment homography
                                ev_slice = transform_events_to_aligned_space(
                                    ev_slice, alignment_M, alignment_scale, image_size=self.H)
                            else:
                                # Simple scaling (realign=False): squash original coords to 256x256
                                ev_slice[:, 0] = ev_slice[:, 0] / cm_img_W * self.H
                                ev_slice[:, 1] = ev_slice[:, 1] / cm_img_H * self.H
                            # Normalise timestamps to [0, 1] within window
                            ev_slice[:, 2] = (ev_slice[:, 2] - t_lo) / (t_hi - t_lo)
                            cm_events_tensor = torch.from_numpy(ev_slice).float().to(self.device)

                    # CM-only mode: active when this intermediate's interval is in cm_only_frames
                    _cm_only = (
                        cm_only_frames is not None
                        and cm_weight > 0
                        and cm_events_tensor is not None
                        and (frame_idx in cm_only_frames or next_frame_idx in cm_only_frames)
                    )

                    # RUN DECA
                    inter_ret_dict = self.run_fitting_with_fixed_camera(
                        in_dict=inter_in_dict,
                        camera_pose=interp_camera,
                        fov=interp_fov,
                        shape_code=shape_code,
                        temporal_smoothing=False,
                        events_tensor=cm_events_tensor,
                        cm_weight=cm_weight,
                        cm_mode=cm_mode,
                        cm_only=_cm_only,
                        cm_no_reg=cm_no_reg,
                        cm_patch=cm_patch,
                        exp_prior_lambda=exp_prior_lambda,
                    )
                    # Failure mode
                    if inter_ret_dict is None:
                        count_failed_itner += 1
                        if fitting_pbar:
                            fitting_pbar.update(1)
                        continue

                    inter_ret_dict['img'] = inter_in_dict['img']
                    inter_ret_dict['img_aligned'] = inter_in_dict['img_aligned']

                    inter_params = {}
                    skip_slice_keys = {'loss_history', 'iwe_first', 'iwe_last'}
                    for key in inter_ret_dict:
                        if key in skip_slice_keys:
                            inter_params[key] = inter_ret_dict[key]
                        else:
                            inter_params[key] = inter_ret_dict[key][0:1] if hasattr(inter_ret_dict[key], '__len__') and len(inter_ret_dict[key]) > 0 else inter_ret_dict[key]
                elif use_cm_occlusion:
                    # Occluded interval: no landmarks, use CM as sole data signal.
                    # Start from interpolated keyframe params, refine with CM only.
                    cm_events_tensor = None
                    t_inter_ns = ev_t_min + inter_t * frame_period_ns
                    half_dt = keyframe_stride * frame_period_ns / (2 * (num_intermediates + 1))
                    t_lo = t_inter_ns - half_dt
                    t_hi = t_inter_ns + half_dt
                    ev_mask = (_ev_all[:, 2] >= t_lo) & (_ev_all[:, 2] < t_hi)
                    if ev_mask.sum() > 100:
                        ev_slice = _ev_all[ev_mask].copy()
                        # Occlusion path uses realign=False, so simple scaling
                        ev_slice[:, 0] = ev_slice[:, 0] / cm_img_W * self.H
                        ev_slice[:, 1] = ev_slice[:, 1] / cm_img_H * self.H
                        ev_slice[:, 2] = (ev_slice[:, 2] - t_lo) / (t_hi - t_lo)
                        cm_events_tensor = torch.from_numpy(ev_slice).float().to(self.device)

                    if cm_events_tensor is not None:
                        # Build in_dict using interpolated FLAME params as prior
                        inter_in_dict_occl = self.prepare_intermediate_data_with_spline_landmarks(
                            base_in_dict=base_in_dict_occl,
                            spline_lmks_478=None,  # no landmarks — will use lerp init only
                            prev_ret_dict=interp_flame_params,
                            original_img_shape=frames[frame_idx].shape[:2],
                        ) if hasattr(self, '_has_spline_lmk_none_support') else base_in_dict_occl

                        # Fall back to base_in_dict_occl with interp params injected
                        inter_in_dict_occl = dict(base_in_dict_occl)
                        for k, v in interp_flame_params.items():
                            inter_in_dict_occl[k] = v

                        inter_ret_dict = self.run_fitting_with_fixed_camera(
                            in_dict=inter_in_dict_occl,
                            camera_pose=interp_camera,
                            fov=interp_fov,
                            shape_code=shape_code,
                            temporal_smoothing=False,
                            events_tensor=cm_events_tensor,
                            cm_weight=cm_weight,
                            cm_mode=cm_mode,
                            cm_only=True,  # no landmarks — CM is the only data signal
                            cm_no_reg=cm_no_reg,
                            cm_patch=cm_patch,
                            exp_prior_lambda=exp_prior_lambda,
                        )

                        if inter_ret_dict is not None:
                            inter_ret_dict['img'] = inter_in_dict_occl['img']
                            inter_ret_dict['img_aligned'] = inter_in_dict_occl.get('img_aligned', inter_in_dict_occl['img'])
                            inter_params = {}
                            for key in inter_ret_dict:
                                if key == 'loss_history':
                                    inter_params[key] = inter_ret_dict[key]
                                else:
                                    inter_params[key] = inter_ret_dict[key][0:1] if hasattr(inter_ret_dict[key], '__len__') and len(inter_ret_dict[key]) > 0 else inter_ret_dict[key]
                        else:
                            inter_params = _lerp_params(frame_A_params, frame_B_params, alpha)
                    else:
                        # Not enough events — fall back to lerp
                        inter_params = _lerp_params(frame_A_params, frame_B_params, alpha)

                else:
                    # DECA lerp mode: pure linear interpolation, no fitting
                    inter_params = _lerp_params(frame_A_params, frame_B_params, alpha)

                inter_params['intermediate_timestamp'] = inter_t
                inter_params['interpolation_alpha'] = alpha

                save_path = output_dir / f'frame_{frame_idx:03d}_intermediate_{inter_idx:03d}.npz'
                np.savez_compressed(save_path, **inter_params)

                # Save visualization (untextured mesh to output/imgs/)
                kf_seq_idx = keyframe_indices.index(frame_idx) if frame_idx in keyframe_indices else frame_idx
                global_idx = kf_seq_idx * (num_intermediates + 1) + inter_idx
                self._save_visualization(inter_params, output_dir, f'img_freeze_frame_{frame_idx:03d}_inter_{inter_idx:03d}.jpg', global_frame_idx=global_idx)

                # Collect metrics for summary
                if 'loss_history' in inter_params and len(inter_params['loss_history']) > 0:
                    final = inter_params['loss_history'][-1]
                    pass2_losses.append(final['total'])
                    if 'facial_error_pixels' in final:
                        pass2_facial_errors.append(final['facial_error_pixels'])
                    if 'eyes_error_pixels' in final:
                        pass2_eye_errors.append(final['eyes_error_pixels'])
                    if 'd_head_pose_mag' in final:
                        pass2_head_pose_offsets.append(final['d_head_pose_mag'])
                    if final.get('iwe_variance', 0) > 0:
                        pass2_cm_variances.append(final['iwe_variance'])

                    # Sample loss curves for iteration-level visualization
                    # Only sample first intermediate of selected intervals
                    if inter_idx == 1 and intervals_sampled % sample_every_n_intervals == 0:
                        label = f"f{frame_idx}"
                        sampled_loss_curves[label] = inter_params['loss_history']

                if inter_idx == 1:
                    intervals_sampled += 1

                if use_wandb:
                    # Offset by len(frames)+1 so Pass 2 steps come after Pass 1 summary
                    global_step = len(frames) + 1 + frame_idx * (num_intermediates + 1) + inter_idx
                    max_pass2_step = max(max_pass2_step, global_step)
                    log_dict = {
                        # Position within the interval (1 = just after keyframe A,
                        # num_intermediates = just before keyframe B).
                        # Enables the "error vs position" plot — the key thesis figure.
                        "pass2/interval_position": inter_idx,
                    }
                    if 'loss_history' in inter_params and len(inter_params['loss_history']) > 0:
                        final = inter_params['loss_history'][-1]
                        log_dict.update({
                            "pass2/loss_total": final['total'],
                            "pass2/loss_facial": final['facial'],
                            "pass2/loss_eyes": final['eyes'],
                        })
                        # Log regularization losses (key for debugging)
                        if 'reg_head_pose' in final:
                            log_dict["pass2/reg_head_pose"] = final['reg_head_pose']
                        if 'reg_jaw' in final:
                            log_dict["pass2/reg_jaw"] = final['reg_jaw']
                        # Log pose offsets (to monitor head rotation fix)
                        if 'd_head_pose_mag' in final:
                            log_dict["pass2/d_head_pose_mag"] = final['d_head_pose_mag']
                        # Log pixel errors
                        if 'facial_error_pixels' in final:
                            log_dict["pass2/facial_error_px"] = final['facial_error_pixels']
                        if 'eyes_error_pixels' in final:
                            log_dict["pass2/eyes_error_px"] = final['eyes_error_pixels']
                        # Linear baseline error — what error would pure linear interpolation give?
                        # interp_lmks is the GT spline landmark position at this timestamp.
                        # interp_flame_params['exp'] is the linearly interpolated expression.
                        # We compare the GT lmks against the linear-interp FLAME prediction
                        # to give a fair per-frame EFT-vs-linear comparison on the same GT.
                        if use_spline_fitting and 'facial_error_pixels' in final:
                            # Compute linear prediction error using the same GT landmarks
                            # Project linear-interp params using the fitted camera
                            try:
                                lmk_gt_norm = inter_in_dict.get('lmks_68')  # (1,68,3) normalized
                                if lmk_gt_norm is not None:
                                    # Linear lmks: interpolate keyframe lmks_68 directly
                                    lmk_A = frame_A_params.get('lmks_68')
                                    lmk_B = frame_B_params.get('lmks_68')
                                    if lmk_A is not None and lmk_B is not None:
                                        lmk_linear = lmk_A * (1 - alpha) + lmk_B * alpha
                                        # Error in the same normalized space, converted to px
                                        diff = (lmk_linear[:, :2] - lmk_gt_norm[0, :, :2])
                                        linear_err_px = float(np.linalg.norm(diff, axis=-1).mean()
                                                              * self.RENDER_SIZE / 2.0)
                                        log_dict["pass2/linear_baseline_error_px"] = linear_err_px
                                        # Improvement = positive means EFT is better
                                        eft_err = final['facial_error_pixels']
                                        log_dict["pass2/improvement_over_linear_px"] = linear_err_px - eft_err
                            except Exception:
                                pass  # non-critical metric, never crash the run

                        # Parameter velocity — temporal smoothness of expression trajectory.
                        # ||exp[t] - exp[t-1]||₂  (lower = smoother motion)
                        if 'exp' in inter_params and _prev_exp is not None:
                            exp_now = inter_params['exp'].flatten()
                            vel = float(np.linalg.norm(exp_now - _prev_exp))
                            log_dict["pass2/param_velocity"] = vel
                        if 'exp' in inter_params:
                            _prev_exp = inter_params['exp'].flatten().copy()

                        # Log learned landmark offset (coordinate space compensation)
                        if 'd_lmk_offset_x' in final:
                            log_dict["pass2/d_lmk_offset_x"] = final['d_lmk_offset_x']
                        if 'd_lmk_offset_y' in final:
                            log_dict["pass2/d_lmk_offset_y"] = final['d_lmk_offset_y']
                        if 'reg_lmk_offset' in final:
                            log_dict["pass2/reg_lmk_offset"] = final['reg_lmk_offset']
                        # CM metrics
                        if 'loss_cm' in final and final['loss_cm'] != 0.0:
                            log_dict["pass2/loss_cm"] = final['loss_cm']
                        if 'iwe_variance' in final and final['iwe_variance'] > 0:
                            log_dict["pass2/iwe_variance"] = final['iwe_variance']
                            # Log variance improvement: final vs initial iteration
                            first = inter_params['loss_history'][0]
                            if first.get('iwe_variance', 0) > 0:
                                log_dict["pass2/iwe_var_ratio"] = final['iwe_variance'] / first['iwe_variance']
                        if 'cm_n_face_events' in final:
                            log_dict["pass2/cm_n_face_events"] = final['cm_n_face_events']
                        if final.get('cm_only', False):
                            log_dict["pass2/cm_only"] = 1
                        # Per-patch CM metrics
                        if final.get('cm_patch_stats'):
                            for pname, pstats in final['cm_patch_stats'].items():
                                log_dict[f"pass2/patch_{pname}_var"] = pstats['variance']
                                log_dict[f"pass2/patch_{pname}_n"] = pstats['n_events']

                    # Log IWE images for sampled intermediates — visual proof of CM sharpening
                    # Shows before/after: blurry events at iter 0 vs sharp events at last iter
                    # use_spline_fitting guard: inter_ret_dict only exists in the spline branch
                    if (use_cm and use_spline_fitting and inter_idx == 1
                            and intervals_sampled % sample_every_n_intervals == 0
                            and inter_ret_dict.get('iwe_first') is not None):
                        def _iwe_to_wandb_img(arr, caption):
                            arr = np.abs(arr)
                            mx = arr.max()
                            if mx > 1e-8:
                                arr = (arr / mx * 255).astype(np.uint8)
                            else:
                                arr = arr.astype(np.uint8)
                            return wandb.Image(arr, caption=caption)
                        log_dict["pass2/iwe_before"] = _iwe_to_wandb_img(
                            inter_ret_dict['iwe_first'], "IWE iter=0 (before CM)")
                        if inter_ret_dict.get('iwe_last') is not None:
                            log_dict["pass2/iwe_after"] = _iwe_to_wandb_img(
                                inter_ret_dict['iwe_last'], "IWE iter=99 (after CM)")

                    # FLAME coefficients for intermediates - track across video
                    if 'head_pose' in inter_params:
                        hp = inter_params['head_pose'].flatten()
                        log_dict["flame/head_pose_x"] = float(hp[0])
                        log_dict["flame/head_pose_y"] = float(hp[1])
                        log_dict["flame/head_pose_z"] = float(hp[2])
                        log_dict["flame/head_pose_mag"] = float(np.linalg.norm(hp))

                    if 'jaw_pose' in inter_params:
                        jp = inter_params['jaw_pose'].flatten()
                        log_dict["flame/jaw_pose_mag"] = float(np.linalg.norm(jp))
                        log_dict["flame/jaw_open"] = float(jp[0])

                    if 'exp' in inter_params:
                        exp = inter_params['exp'].flatten()
                        log_dict["flame/exp_mag"] = float(np.linalg.norm(exp))
                        for i in range(min(5, len(exp))):
                            log_dict[f"flame/exp_{i}"] = float(exp[i])

                    if 'cam' in inter_params:
                        cam = inter_params['cam'].flatten()
                        log_dict["flame/cam_rot_mag"] = float(np.linalg.norm(cam[:3]))
                        log_dict["flame/cam_trans_z"] = float(cam[5]) if len(cam) > 5 else 0

                    if log_dict:
                        wandb.log(log_dict, step=global_step)

                if fitting_pbar:
                    fitting_pbar.update(1)

        if fitting_pbar:
            fitting_pbar.close()
        print(f"  Pass 2 complete. Fitted: {total_to_fit}, Cached: {total_cached}, Failed: {count_failed_itner}")

        # Log PASS 2 summary
        if use_wandb:
            # Log sampled iteration curves (each intermediate as a separate line)
            if sampled_loss_curves:
                print(f"  Logging {len(sampled_loss_curves)} sampled optimization curves to wandb...")
                # Define custom x-axis for iteration curves
                wandb.define_metric("optim_curves/*", step_metric="iteration")

                # Find max iterations across all samples
                max_iters = max(len(hist) for hist in sampled_loss_curves.values())

                # Log iteration by iteration so curves appear on same chart
                for iter_idx in range(max_iters):
                    iter_log = {"iteration": iter_idx}
                    for label, history in sampled_loss_curves.items():
                        if iter_idx < len(history):
                            iter_log[f"optim_curves/{label}"] = history[iter_idx]['total']
                    wandb.log(iter_log)

            summary_step = max_pass2_step + 1 if max_pass2_step is not None else len(frames) + 1
            summary_dict = {
                "pass2_summary/total_fitted": total_to_fit,
                "pass2_summary/total_cached": total_cached,
                "pass2_summary/total_failed": count_failed_itner,
            }
            # Add aggregate metrics
            if pass2_losses:
                summary_dict["pass2_summary/avg_loss"] = float(np.mean(pass2_losses))
                summary_dict["pass2_summary/max_loss"] = float(np.max(pass2_losses))
            if pass2_facial_errors:
                summary_dict["pass2_summary/avg_facial_error_px"] = float(np.mean(pass2_facial_errors))
                summary_dict["pass2_summary/max_facial_error_px"] = float(np.max(pass2_facial_errors))
            if pass2_eye_errors:
                summary_dict["pass2_summary/avg_eye_error_px"] = float(np.mean(pass2_eye_errors))
            if pass2_head_pose_offsets:
                summary_dict["pass2_summary/avg_head_pose_offset"] = float(np.mean(pass2_head_pose_offsets))
                summary_dict["pass2_summary/max_head_pose_offset"] = float(np.max(pass2_head_pose_offsets))
            if pass2_cm_variances:
                summary_dict["pass2_summary/avg_iwe_variance"] = float(np.mean(pass2_cm_variances))
                summary_dict["pass2_summary/cm_active_fraction"] = len(pass2_cm_variances) / max(total_to_fit, 1)
            wandb.log(summary_dict, step=summary_step)

            # Log overall timing
            total_time = time_module.time() - pass_start_time
            wandb.log({
                "overall/total_time_seconds": total_time,
                "overall/time_per_frame_seconds": total_time / len(frames) if len(frames) > 0 else 0,
            }, step=summary_step + 1)

        wandb.finish()
    
    def run_fitting_with_fixed_camera(
        self,
        in_dict: Dict[str, Any],
        camera_pose: np.ndarray,
        fov: float,
        shape_code: Optional[np.ndarray] = None,
        temporal_smoothing: bool = False,
        events_tensor: Optional[torch.Tensor] = None,
        cm_weight: float = 0.0,
        cm_mode: str = '3d',
        cm_only: bool = False,
        cm_no_reg: bool = False,
        cm_patch: bool = False,
        exp_prior_lambda: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Run landmark-based fitting with a FIXED camera pose (skip Stage 1).

        This is used for intermediate frames where we want to keep the camera
        from the initial frame fit rather than re-estimating it.

        Args:
            in_dict: Prepared input dict with landmarks, image, etc.
            camera_pose: Fixed camera pose [1, 6] (rotation + translation)
            fov: Fixed field of view in degrees
            shape_code: Optional canonical shape code
            temporal_smoothing: Whether to apply temporal smoothing
            events_tensor: Optional [N, 4] tensor (x, y, t, p) in FLAME fitting space
                          (256x256 coords, t normalised to [0,1]). For CM loss.
            cm_weight: Weight for contrast maximisation loss (0 = disabled).
            cm_only: If True, drop landmark/eye losses and use CM + regularization only.
                     Requires cm_weight > 0 and events_tensor to be non-None.
            cm_patch: If True, compute per-region IWE patches (mouth, eyes) instead
                      of a single global IWE. Provides targeted gradients per region.

        Returns:
            ret_dict with fitting results, or None if failed
        """
        batch_size = in_dict['img'].shape[0]
        if shape_code is None: 
            canonical_shape = False
        else: 
            canonical_shape = True
        
        # Prepare parameters
        params = {}
        for key in ['shape', 'exp', 'head_pose', 'jaw_pose', 'tex', 'light']:
            if key == 'shape' and shape_code is not None:
                params[key] = np.repeat(shape_code, batch_size, axis=0)
            else:
                params[key] = in_dict[key]
        # Lerp-initialised eye_pose (or base estimate) threaded in via in_dict. When absent we fall
        # back to zeros for backward compatibility with callers that never set it.
        if 'eye_pose' in in_dict and in_dict['eye_pose'] is not None:
            params['eye_pose'] = in_dict['eye_pose']
        else:
            params['eye_pose'] = None

        # Prepare ground truth landmarks
        gt_landmarks = torch.from_numpy(in_dict['gt_landmarks']).to(self.device).detach()
        if self.use_ear_landmarks and 'gt_ear_landmarks' in in_dict:
            gt_ear_landmarks = torch.from_numpy(in_dict['gt_ear_landmarks']).to(self.device).detach()
        else:
            gt_ear_landmarks = None
        gt_eye_landmarks = torch.from_numpy(in_dict['gt_eye_landmarks']).to(self.device).detach()

        # Prepare FLAME coefficients
        shape = torch.from_numpy(params['shape']).to(self.device).detach()
        exp = torch.from_numpy(params['exp']).to(self.device).detach()
        head_pose = torch.from_numpy(params['head_pose']).to(self.device).detach()
        jaw_pose = torch.from_numpy(params['jaw_pose']).to(self.device).detach()
        # NOTE: We keep head_pose from interpolation (don't zero it) so FLAME can handle
        # head rotation while camera stays fixed. This prevents the "face out of frame" issue
        # that occurred when camera rotation was optimized.

        # Pass-through neck_pose from lerp init (not optimized here). Without this, intermediates
        # default to zero neck — on head-motion sequences this drops the keyframe neck rotation
        # and adds 10-20 mm of vertex error.
        if 'neck_pose' in in_dict and in_dict['neck_pose'] is not None:
            neck_init = np.asarray(in_dict['neck_pose'], dtype=np.float32)
            if neck_init.ndim == 1:
                neck_init = neck_init[None]
            if neck_init.shape[0] != batch_size:
                neck_init = np.broadcast_to(neck_init, (batch_size, 3)).copy()
            neck_pose = torch.from_numpy(neck_init).to(self.device).detach()
        else:
            neck_pose = torch.zeros([batch_size, 3], dtype=torch.float32, device=self.device)

        # Optimization loop
        loss_history = []
        num_iters = 300 if cm_only else 100  # More iterations for CM-only (events need longer to converge)
        _iwe_first: Optional[np.ndarray] = None
        _iwe_last: Optional[np.ndarray] = None

        # Camera pose is FULLY FIXED for intermediates (both rotation and translation).
        # The interpolated camera between flanking frames is already correct.
        base_camera_pose = torch.from_numpy(camera_pose).float().to(self.device)
        fixed_rotation = base_camera_pose[:, :3].detach()     # [1, 3]
        fixed_translation = base_camera_pose[:, 3:].detach()  # [1, 3]

        optimized_fov = torch.tensor([fov], dtype=torch.float32, device=self.device)
        optimized_focal_length = fov_to_focal(fov=optimized_fov, sensor_size=self.H)
        Ks = build_intrinsics(focal_length=optimized_focal_length, image_size=self.H).detach()

        # Prepare expression code offsets (to be optimized)
        d_exp = torch.zeros(params['exp'].shape)
        d_exp = nn.Parameter(d_exp.float().to(self.device))

        # Jaw and head pose offsets: only optimized in CM-only mode where events
        # provide the gradient signal. In landmark mode these caused artifacts by
        # compensating for coordinate space mismatch rather than actual motion.
        d_jaw = torch.zeros(params['jaw_pose'].shape)
        d_jaw = nn.Parameter(d_jaw.float().to(self.device))
        d_head_pose = torch.zeros(params['head_pose'].shape)
        d_head_pose = nn.Parameter(d_head_pose.float().to(self.device))

        # Prepare eyes poses (to be optimized). Init from lerp (prev_ret_dict) when available
        # so intermediates inherit the flanking keyframe eye state — critical for eye-motion
        # sequences (e.g. EXP-2-eyes) where zero-init wipes out the keyframe supervision.
        if params['eye_pose'] is not None:
            eye_init = np.asarray(params['eye_pose'], dtype=np.float32)
            if eye_init.ndim == 1:
                eye_init = eye_init[None]
            if eye_init.shape[0] != batch_size:
                eye_init = np.broadcast_to(eye_init, (batch_size, 6)).copy()
            eye_pose = torch.from_numpy(eye_init).to(self.device)
        else:
            eye_pose = torch.zeros([batch_size, 6]).to(self.device)
        eye_pose = nn.Parameter(eye_pose.float())

        # Prepare landmark offset (for landmark-based fitting only)
        d_lmk_offset = torch.zeros([batch_size, 2])
        d_lmk_offset = nn.Parameter(d_lmk_offset.float().to(self.device))

        if cm_only:
            # CM-only: optimize expression + eyes only. Jaw/head_pose stay frozen
            # at interpolated values — optimizing them causes divergence (the optimizer
            # exploits CM by moving the whole head rather than refining expression).
            fine_params = [
                {'params': [d_exp], 'lr': 0.015},
                {'params': [eye_pose], 'lr': 0.03},
            ]
        else:
            # Landmark mode: only expression + eyes + landmark offset
            fine_params = [
                {'params': [d_exp], 'lr': 0.01},
                {'params': [eye_pose], 'lr': 0.03},
                {'params': [d_lmk_offset], 'lr': 0.01},
            ]

        e_opt_fine = torch.optim.Adam(fine_params, weight_decay=0.0001)

        optimized_camera_pose = torch.cat([fixed_rotation, fixed_translation], dim=-1)

        # Pre-compute patch regions for CM from initial FLAME landmarks
        _cm_patch_regions = None
        _cm_patch_stats = None
        if cm_patch and cm_weight > 0 and events_tensor is not None:
            with torch.no_grad():
                _init_verts, _, _ = self.flame(
                    shape_params=shape, expression_params=exp,
                    head_pose_params=head_pose, jaw_pose_params=jaw_pose,
                    neck_pose_params=neck_pose,
                    eye_pose_params=torch.zeros([batch_size, 6], device=self.device),
                )
                _init_clip = batch_perspective_projection(
                    verts=_init_verts, camera_pose=optimized_camera_pose,
                    K=Ks, image_size=self.H, near=self.znear, far=self.zfar,
                )
                _init_ndc = batch_verts_clip_to_ndc(_init_clip)
                _init_screen = batch_verts_ndc_to_screen(_init_ndc, image_size=self.H)
                _init_lmk_68 = self.flame.seletec_3d68(_init_screen)
                _cm_patch_regions = compute_patch_regions(
                    _init_lmk_68[0, :, :2], padding_factor=0.3,
                    H=self.H, W=self.H)

        for iter in range(num_iters):
            optimized_shape = shape
            optimized_exp = exp + d_exp
            optimized_jaw = jaw_pose + d_jaw
            optimized_head_pose = head_pose + d_head_pose

            vertices, _, _ = self.flame(
                shape_params=optimized_shape,
                expression_params=optimized_exp,
                head_pose_params=optimized_head_pose,
                jaw_pose_params=optimized_jaw,
                neck_pose_params=neck_pose,
                eye_pose_params=eye_pose
            )

            # Project to 2D
            verts_clip = batch_perspective_projection(
                verts=vertices, camera_pose=optimized_camera_pose,
                K=Ks, image_size=self.H, near=self.znear, far=self.zfar
            )
            verts_ndc_3d = batch_verts_clip_to_ndc(verts_clip)

            landmarks3d = self.flame.seletec_3d68(verts_ndc_3d)
            landmarks2d = landmarks3d[:, :, :2]
            eyes_landmarks2d = verts_ndc_3d[:, self.R_EYE_INDICES + self.L_EYE_INDICES, :2]

            # Apply learned landmark offset to GT landmarks
            # This compensates for coordinate space mismatch between keyframe and intermediate landmarks
            # d_lmk_offset is [batch, 2], broadcast to [batch, num_landmarks, 2]
            gt_landmarks_adjusted = gt_landmarks + d_lmk_offset.unsqueeze(1)
            gt_eye_landmarks_adjusted = gt_eye_landmarks + d_lmk_offset.unsqueeze(1)

            loss_facial = compute_l1_distance_per_sample(landmarks2d[:, 17:, :2], gt_landmarks_adjusted[:, 17:, :2]).sum() * 500
            loss_eyes = compute_l1_distance_per_sample(eyes_landmarks2d, gt_eye_landmarks_adjusted).sum() * 500
            # When snap-to-lerp prior is active, disable the pull-to-mean-face reg.
            # The two fight each other: loss_reg_exp pulls optimized_exp toward 0,
            # but loss_prior_exp pulls toward the lerp init (which may be far from 0
            # and is the quantity we actually trust for intermediates).
            if exp_prior_lambda > 0:
                loss_reg_exp = torch.tensor(0.0, device=self.device)
            else:
                loss_reg_exp = torch.sum(optimized_exp**2) * 0.025
            loss_reg_jaw = torch.sum(d_jaw**2) * 1.0
            loss_reg_head_pose = torch.sum(d_head_pose**2) * 1.0
            # Regularize landmark offset - keep it reasonable (expect ~0.1-0.15 in normalized coords)
            loss_reg_lmk_offset = torch.sum(d_lmk_offset**2) * 10.0
            # Snap-to-lerp prior: penalize expression drift from keyframe-interpolated init.
            # exp is the lerp-init value (from prev_ret_dict=interp_flame_params); d_exp is
            # the learned offset. Penalising d_exp pulls the fit back toward the init, which
            # keeps intermediates in whatever coefficient basis the keyframes live in.
            loss_prior_exp = torch.sum(d_exp**2) * exp_prior_lambda

            if temporal_smoothing and batch_size >= 2:
                loss_reg_exp_smooth = (torch.sum((optimized_exp[1:] - optimized_exp[:-1]) ** 2) / 2) * 0.1
            else:
                loss_reg_exp_smooth = 0

            # Contrast Maximisation loss (2D or 3D flow)
            loss_cm = torch.tensor(0.0, device=self.device)
            cm_n_face_events = 0
            warped_xy = None
            face_events = None
            if cm_weight > 0 and events_tensor is not None and events_tensor.shape[0] > 100:
                faces_batch = self.flame.faces_tensor.unsqueeze(0).expand(batch_size, -1, -1)

                if cm_mode == '3d':
                    # Exact per-event warp via 3D FLAME camera-space geometry
                    with torch.no_grad():
                        verts_init, _, _ = self.flame(
                            shape_params=shape,
                            expression_params=exp,
                            head_pose_params=head_pose,
                            jaw_pose_params=jaw_pose,
                            neck_pose_params=neck_pose,
                            eye_pose_params=torch.zeros_like(eye_pose),
                        )
                        clip_init = batch_perspective_projection(
                            verts=verts_init, camera_pose=optimized_camera_pose,
                            K=Ks, image_size=self.H, near=self.znear, far=self.zfar,
                        )
                        ndc_init = batch_verts_clip_to_ndc(clip_init)
                        verts_cam_t0 = verts_to_camera_space(verts_init, optimized_camera_pose)[0]
                    verts_cam_t1 = verts_to_camera_space(vertices, optimized_camera_pose)[0]

                    if not hasattr(self, '_cm_mesh_rasterizer'):
                        self._cm_mesh_rasterizer = FlameMeshRasterizer(image_size=self.H).to(self.device)
                    pix_to_face, bary_coords, face_mask = self._cm_mesh_rasterizer(ndc_init, faces_batch)
                    # In cm_only mode (occluded/profile), skip face mask — use all events
                    face_events = events_tensor if cm_only else filter_events_to_mask(events_tensor, face_mask[0])
                    cm_n_face_events = face_events.shape[0]
                    if cm_n_face_events > 50:
                        warped_xy, _ = compute_per_event_warp_3d(
                            events_xytp=face_events,
                            pix_to_face=pix_to_face[0],
                            bary_coords=bary_coords[0],
                            verts_cam_t0=verts_cam_t0,
                            verts_cam_t1=verts_cam_t1,
                            faces=self.flame.faces_tensor,
                            K=Ks[0],
                            t_ref=0.5,
                        )

                elif cm_mode == '2d':
                    # Dense NDC flow map rasterised from FLAME vertex displacements
                    if not hasattr(self, '_cm_flow_rasterizer'):
                        self._cm_flow_rasterizer = FlameFlowRasterizer(image_size=self.H).to(self.device)
                    flow_map, face_mask = compute_flame_flow(
                        flame_model=self.flame,
                        shape=shape,
                        exp_t0=exp,              exp_t1=optimized_exp,
                        head_pose_t0=head_pose,  head_pose_t1=head_pose,
                        jaw_pose_t0=jaw_pose,    jaw_pose_t1=jaw_pose,
                        eye_pose_t0=torch.zeros_like(eye_pose), eye_pose_t1=eye_pose,
                        camera_pose=optimized_camera_pose,
                        fov=fov, image_size=self.H,
                        faces=faces_batch,
                        znear=self.znear, zfar=self.zfar,
                        flow_rasterizer=self._cm_flow_rasterizer,
                    )
                    flow_map_px = flow_map[0] * (self.H / 2.0)  # NDC → pixels [H, W, 2]
                    face_events = events_tensor if cm_only else filter_events_to_mask(events_tensor, face_mask[0])
                    cm_n_face_events = face_events.shape[0]
                    if cm_n_face_events > 50:
                        per_event_flow = lookup_flow_at_events(face_events, flow_map_px)
                        warped_xy = warp_events(face_events, per_event_flow, t_ref=0.5)

                # Common: IWE → variance → loss
                if warped_xy is not None:
                    if _cm_patch_regions is not None:
                        # Patch IWE: per-region variances + global catch-all
                        iwe_var, _cm_patch_stats, iwe = compute_patch_iwe_loss(
                            face_events, warped_xy, _cm_patch_regions,
                            self.H, self.H, min_events=30)
                    else:
                        # Single global IWE (original behaviour)
                        iwe = bilinear_splat(warped_xy, face_events[:, 3], self.H, self.H)
                        iwe_var = iwe.var()
                        _cm_patch_stats = None
                    if iter == 0:
                        _iwe_first = iwe.detach().cpu().numpy()
                    elif iter == num_iters - 1:
                        _iwe_last = iwe.detach().cpu().numpy()
                    loss_cm = -iwe_var * cm_weight

            if cm_only and cm_no_reg and cm_weight > 0:
                # Pure CM: no landmarks, no regularization — events are the only signal
                loss = loss_cm
                if not loss.requires_grad:
                    continue  # no events this iteration, skip backward
            elif cm_only and cm_weight > 0:
                # CM + regularization: no landmarks, but keep priors on all optimized params
                loss = loss_cm + loss_reg_exp + loss_reg_exp_smooth + loss_reg_jaw + loss_reg_head_pose + loss_prior_exp
            else:
                # Full loss: landmarks + regularization + optional CM
                loss = loss_facial + loss_eyes + loss_reg_exp + loss_reg_lmk_offset + loss_reg_exp_smooth + loss_cm + loss_prior_exp
            loss = torch.nan_to_num(loss, nan=0.0, posinf=1e4)

            # Compute landmark errors in pixels (using adjusted GT landmarks)
            facial_error = compute_l1_distance_per_sample(landmarks2d[:, 17:, :2], gt_landmarks_adjusted[:, 17:, :2]).mean().item()
            eyes_error = compute_l1_distance_per_sample(eyes_landmarks2d, gt_eye_landmarks_adjusted).mean().item()

            loss_history.append({
                'iter': iter,
                'total': loss.item(),
                'facial': loss_facial.item(),
                'eyes': loss_eyes.item(),
                'reg_exp': loss_reg_exp.item(),
                'reg_jaw': loss_reg_jaw.item(),
                'reg_head_pose': loss_reg_head_pose.item(),
                'reg_lmk_offset': loss_reg_lmk_offset.item(),
                'loss_cm': loss_cm.item(),
                'iwe_variance': (-loss_cm.item() / cm_weight) if cm_weight > 0 and loss_cm.item() != 0.0 else 0.0,
                'cm_n_face_events': cm_n_face_events if (cm_weight > 0 and events_tensor is not None) else 0,
                'facial_error_pixels': facial_error,
                'eyes_error_pixels': eyes_error,
                'd_lmk_offset_x': float(d_lmk_offset[0, 0].item()),
                'd_lmk_offset_y': float(d_lmk_offset[0, 1].item()),
                'cm_only': cm_only,
                'cm_patch_stats': _cm_patch_stats,
            })

            e_opt_fine.zero_grad()
            loss.backward()
            e_opt_fine.step()

        # Prepare results
        with torch.no_grad():
            optimized_shape = shape
            optimized_exp = exp + d_exp

            vertices, _, _ = self.flame(
                shape_params=optimized_shape,
                expression_params=optimized_exp,
                head_pose_params=head_pose,  # Use interpolated head pose directly
                jaw_pose_params=jaw_pose,    # Use interpolated jaw directly
                neck_pose_params=neck_pose,
                eye_pose_params=eye_pose
            )

            verts_clip = batch_perspective_projection(
                verts=vertices, camera_pose=optimized_camera_pose,
                K=Ks, image_size=self.H, near=self.znear, far=self.zfar
            )
            verts_ndc_3d = batch_verts_clip_to_ndc(verts_clip)
            verts_screen_3d = batch_verts_ndc_to_screen(verts_ndc_3d, image_size=self.H)
            landmarks_3d_screen = self.flame.seletec_3d68(verts_screen_3d).detach().cpu().numpy()
            landmarks_2d_screen = landmarks_3d_screen[:, :, :2]
            verts_screen_2d = verts_screen_3d.detach().cpu().numpy()
            eye_landmarks2d_screen = verts_screen_2d[:, self.R_EYE_INDICES + self.L_EYE_INDICES, :]
            ear_landmarks2d_screen = verts_screen_2d[:, self.R_EAR_INDICES + self.L_EAR_INDICES, :]

            rendered_mesh_shape_img, rendered_mesh_shape = prepare_batch_visualized_results(
                vertices, self.faces, in_dict, verts_ndc_3d, self.RENDER_SIZE,
                landmarks_2d_screen, eye_landmarks2d_screen, ear_landmarks2d_screen
            )

            # Convert rotation back to Euler
            cam_out = optimized_camera_pose.clone()
            cam_out[:, :3] = rotation_vector_to_euler_angles(rot_vec=optimized_camera_pose[:, :3])

        ret_dict = {
            'shape': optimized_shape.detach().cpu().numpy(),
            'exp': optimized_exp.detach().cpu().numpy(),
            'head_pose': optimized_head_pose.detach().cpu().numpy(),
            'jaw_pose': optimized_jaw.detach().cpu().numpy(),
            'neck_pose': neck_pose.detach().cpu().numpy(),
            'eye_pose': eye_pose.detach().cpu().numpy(),
            'tex': params['tex'],
            'light': params['light'],
            'cam': cam_out.detach().cpu().numpy(),
            'fov': optimized_fov.detach().cpu().numpy(),
            'K': Ks.detach().cpu().numpy(),
            'img_rendered': rendered_mesh_shape_img,
            'shape_rendered': rendered_mesh_shape,
            'loss_history': loss_history,
            'iwe_first': _iwe_first,
            'iwe_last': _iwe_last,
        }

        return ret_dict

    # Useful in the case we start to instead of LERP DECA param go for fit without MP!
    # def prepare_data_dict_with_ETAP_landmark(
    #     self,
    #     img: np.ndarray,
    #     external_lmks_478: np.ndarray,
    #     realign: bool = True
    # ) -> Optional[Dict[str, Any]]:
        """
        Prepare in_dict for fitting using externally-provided 478 landmarks
        (e.g. from ETAP) instead of running MediaPipe detection.

        Same as prepare_intermediate_data_from_image but bypasses MediaPipe,
        so it works on frames where MediaPipe fails to detect a face.

        Args:
            img: image numpy array [H, W, 3] uint8 RGB
            external_lmks_478: 478 MediaPipe-format landmarks (478, 2) in image pixel coords
            realign: whether to re-align the image using landmarks

        Returns:
            in_dict or None
        """
        lmks_dense = external_lmks_478.astype(np.float32)
        lmks_68 = convert_landmarks_mediapipe_to_dlib(lmks_mp=lmks_dense)
        lmks_68_orig = lmks_68.copy()  # preserve for alignment homography

        img_aligned = image_align(img, face_landmarks=lmks_68, output_size=self.IMG_SIZE,
                                  standard='tracking', padding_mode='constant')

        if realign:
            img = img_aligned

        # Face parsing
        parsing_mask = self.face_parser.run(img)
        if realign:
            parsing_mask_aligned = parsing_mask
        else:
            parsing_mask_aligned = self.face_parser.run(img_aligned)

        # Eye landmarks from 478 set
        lmks_eyes = lmks_dense[self.R_EYE_MP_LMKS + self.L_EYE_MP_LMKS]  # (10, 2)

        # DECA/MICA initialization from the real image
        recon_dict = self.run_reconstruction_models(img=np.copy(img), lmks_68=np.copy(lmks_68))

        # Resize image and landmarks to RENDER_SIZE
        img_resized = cv2.resize(img, (self.RENDER_SIZE, self.RENDER_SIZE))
        img_h, img_w = img.shape[:2]
        scale_x = self.RENDER_SIZE / img_w
        scale_y = self.RENDER_SIZE / img_h

        lmks_68_resized = lmks_68.copy()
        lmks_68_resized[:, 0] *= scale_x
        lmks_68_resized[:, 1] *= scale_y

        lmks_eyes_resized = lmks_eyes.copy()
        lmks_eyes_resized[:, 0] *= scale_x
        lmks_eyes_resized[:, 1] *= scale_y

        # Normalize to [-1, 1]
        lmks_68_resized[:, :2] = lmks_68_resized[:, :2] / float(self.RENDER_SIZE) * 2 - 1
        lmks_eyes_resized[:, :2] = lmks_eyes_resized[:, :2] / float(self.RENDER_SIZE) * 2 - 1

        in_dict = {
            'img': np.array([img], dtype=np.uint8),
            'parsing': parsing_mask[None],
            'img_resized': np.array([img_resized], dtype=np.uint8),
            'img_aligned': np.array([img_aligned], dtype=np.uint8),
            'parsing_aligned': parsing_mask_aligned[None],
            'shape': recon_dict['shape'],
            'exp': recon_dict['exp'],
            'head_pose': recon_dict['head_pose'],
            'jaw_pose': recon_dict['jaw_pose'],
            'tex': recon_dict['tex'],
            'light': recon_dict['light'],
            'blendshape_scores': np.zeros([1, 52], dtype=np.float32),
            'gt_landmarks': lmks_68_resized[None].astype(np.float32),
            'gt_eye_landmarks': lmks_eyes_resized[None].astype(np.float32),
        }

        if self.use_ear_landmarks:
            ear_landmarks = self.detect_ear_landmarks(img_resized)
            in_dict['gt_ear_landmarks'] = ear_landmarks[None]

        # Store original-space landmarks for alignment homography (CM event transform)
        in_dict['_align_lmks_68'] = lmks_68_orig

        return in_dict

    def prepare_intermediate_data_with_spline_landmarks(
        self,
        base_in_dict: Dict[str, Any],
        spline_lmks_478: np.ndarray,
        prev_ret_dict: Optional[Dict[str, Any]] = None,
        original_img_shape: tuple = None
    ) -> Dict[str, Any]:
        """
        Prepare in_dict for intermediate fitting using spline-interpolated landmarks.

        Args:
            base_in_dict: The in_dict from the frame's initial fit (contains img, parsing, etc.)
            spline_lmks_478: Spline-interpolated 478 MediaPipe landmarks at this intermediate time
                             Shape: (478, 2) in ORIGINAL image pixel coordinates
            prev_ret_dict: Optional previous fit results to use for shape/exp/pose initialization
            original_img_shape: (H, W) of the original image - needed because spline landmarks
                               are in original coords, not the resized base_in_dict['img'] coords

        Returns:
            in_dict suitable for run_fitting (landmark-only)
        """
        # Start with a copy of the base in_dict
        in_dict = {}
        
        # Copy image-related fields from base
        for key in ['img', 'parsing', 'img_resized', 'img_aligned', 'parsing_aligned']:
            if key in base_in_dict:
                in_dict[key] = base_in_dict[key]
        
        # Use previous fit's coefficients if available, otherwise use base estimates
        if prev_ret_dict is not None:
            in_dict['shape'] = prev_ret_dict.get('shape', base_in_dict['shape'])
            in_dict['exp'] = prev_ret_dict.get('exp', base_in_dict['exp'])
            in_dict['head_pose'] = prev_ret_dict.get('head_pose', base_in_dict['head_pose'])
            in_dict['neck_pose'] = prev_ret_dict.get('neck_pose', base_in_dict.get('neck_pose'))
            in_dict['jaw_pose'] = prev_ret_dict.get('jaw_pose', base_in_dict['jaw_pose'])
            in_dict['eye_pose'] = prev_ret_dict.get('eye_pose', base_in_dict.get('eye_pose'))
            in_dict['tex'] = prev_ret_dict.get('tex', base_in_dict['tex'])
            in_dict['light'] = prev_ret_dict.get('light', base_in_dict['light'])
        else:
            for key in ['shape', 'exp', 'head_pose', 'jaw_pose', 'tex', 'light']:
                in_dict[key] = base_in_dict[key]
            if 'eye_pose' in base_in_dict:
                in_dict['eye_pose'] = base_in_dict['eye_pose']
            if 'neck_pose' in base_in_dict:
                in_dict['neck_pose'] = base_in_dict['neck_pose']
        
        # Convert 478 MediaPipe landmarks to 68 dlib-style landmarks
        lmks_68 = convert_landmarks_mediapipe_to_dlib(lmks_mp=spline_lmks_478)  # (68, 2)
        
        # Get eye landmarks from the 478 MediaPipe landmarks
        R_EYE_MP_LMKS = [468, 469, 470, 471, 472]
        L_EYE_MP_LMKS = [473, 474, 475, 476, 477]
        lmks_eyes = spline_lmks_478[R_EYE_MP_LMKS + L_EYE_MP_LMKS]  # (10, 2)
        
        # Resize landmarks to match RENDER_SIZE (256) and normalize to [-1, 1]
        # IMPORTANT: spline_lmks are in ORIGINAL image coordinates, not the resized base_in_dict['img']
        if original_img_shape is not None:
            orig_h, orig_w = original_img_shape
        else:
            # Fallback to base_in_dict img size (may be wrong if image was resized)
            orig_h, orig_w = base_in_dict['img'].shape[1:3]

        # Scale landmarks from original image coords to RENDER_SIZE coords
        scale_x = self.RENDER_SIZE / orig_w
        scale_y = self.RENDER_SIZE / orig_h
        
        lmks_68_resized = lmks_68.copy()
        lmks_68_resized[:, 0] = lmks_68[:, 0] * scale_x
        lmks_68_resized[:, 1] = lmks_68[:, 1] * scale_y
        
        lmks_eyes_resized = lmks_eyes.copy()
        lmks_eyes_resized[:, 0] = lmks_eyes[:, 0] * scale_x
        lmks_eyes_resized[:, 1] = lmks_eyes[:, 1] * scale_y
        
        # Normalize to [-1, 1]
        lmks_68_resized[:, :2] = lmks_68_resized[:, :2] / float(self.RENDER_SIZE) * 2 - 1
        lmks_eyes_resized[:, :2] = lmks_eyes_resized[:, :2] / float(self.RENDER_SIZE) * 2 - 1
        
        # Set ground truth landmarks
        in_dict['gt_landmarks'] = lmks_68_resized[None].astype(np.float32)  # [1, 68, 2]
        in_dict['gt_eye_landmarks'] = lmks_eyes_resized[None].astype(np.float32)  # [1, 10, 2]
        
        # Blendshape scores: use from base (we don't have a spline for these yet)
        # TODO: Could also fit splines to blendshape scores if needed
        in_dict['blendshape_scores'] = base_in_dict.get('blendshape_scores', 
                                                         np.zeros([1, 52], dtype=np.float32))
        
        # Ear landmarks: copy from base_in_dict if present
        if 'gt_ear_landmarks' in base_in_dict:
            in_dict['gt_ear_landmarks'] = base_in_dict['gt_ear_landmarks']
        
        return in_dict

    def prepare_keyframe_data_with_spline_landmarks(
        self,
        img: np.ndarray,
        spline_lmks_478: np.ndarray,
        realign: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        Prepare in_dict for KEYFRAME fitting using spline landmarks.

        This ensures keyframes use the same landmark coordinate space as intermediates,
        avoiding the aspect ratio mismatch that occurs when MediaPipe detects on
        resized 256x256 images vs original resolution.

        Args:
            img: Original image [H, W, 3] uint8 RGB
            spline_lmks_478: Spline landmarks at this frame time (478, 2) in ORIGINAL coords
            realign: Whether to realign the image (same as prepare_intermediate_data_from_image)

        Returns:
            in_dict suitable for self.run() optimization, or None if face detection fails
        """
        # Get image dimensions
        orig_h, orig_w = img.shape[:2]

        # Run MediaPipe for face detection and blendshape scores (not for landmark GT!)
        lmks_dense, blend_scores = self.mediapipe_face_detection(img)
        if lmks_dense is None:
            return None

        # Use MediaPipe landmarks for alignment (face crop positioning)
        lmks_68_for_align = convert_landmarks_mediapipe_to_dlib(lmks_mp=lmks_dense)
        img_aligned = image_align(img, face_landmarks=lmks_68_for_align, output_size=self.IMG_SIZE,
                                  standard='tracking', padding_mode='constant')

        if realign:
            img = img_aligned

        # Run face parsing
        parsing_mask = self.face_parser.run(img)
        if realign:
            parsing_mask_aligned = parsing_mask
        else:
            parsing_mask_aligned = self.face_parser.run(img_aligned)

        # Run DECA/reconstruction models for FLAME initialization
        # Use MediaPipe landmarks for reconstruction (it expects specific format)
        recon_dict = self.run_reconstruction_models(img=np.copy(img), lmks_68=np.copy(lmks_68_for_align))

        # Resize image for rendering
        img_resized = cv2.resize(img, (self.RENDER_SIZE, self.RENDER_SIZE))

        # === KEY CHANGE: Use spline landmarks instead of MediaPipe on resized image ===
        # Convert 478 MediaPipe landmarks to 68 dlib-style
        lmks_68 = convert_landmarks_mediapipe_to_dlib(lmks_mp=spline_lmks_478)  # (68, 2)

        # Get eye landmarks from 478 format
        R_EYE_MP_LMKS = [468, 469, 470, 471, 472]
        L_EYE_MP_LMKS = [473, 474, 475, 476, 477]
        lmks_eyes = spline_lmks_478[R_EYE_MP_LMKS + L_EYE_MP_LMKS]  # (10, 2)

        # Scale from original image coords to RENDER_SIZE and normalize to [-1, 1]
        # This is the SAME formula used for intermediates!
        scale_x = self.RENDER_SIZE / orig_w
        scale_y = self.RENDER_SIZE / orig_h

        lmks_68_resized = lmks_68.copy()
        lmks_68_resized[:, 0] = lmks_68[:, 0] * scale_x
        lmks_68_resized[:, 1] = lmks_68[:, 1] * scale_y
        lmks_68_resized[:, :2] = lmks_68_resized[:, :2] / float(self.RENDER_SIZE) * 2 - 1

        lmks_eyes_resized = lmks_eyes.copy()
        lmks_eyes_resized[:, 0] = lmks_eyes[:, 0] * scale_x
        lmks_eyes_resized[:, 1] = lmks_eyes[:, 1] * scale_y
        lmks_eyes_resized[:, :2] = lmks_eyes_resized[:, :2] / float(self.RENDER_SIZE) * 2 - 1

        # Prepare ear landmarks if needed
        if self.use_ear_landmarks:
            ear_landmarks = self.detect_ear_landmarks(img_resized)  # Still on resized (less critical)

        # Build the in_dict
        in_dict = {
            'img': np.array([img], dtype=np.uint8),                    # [1, H, W, 3]
            'parsing': parsing_mask[None],                              # [1, 512, 512]
            'img_resized': np.array([img_resized], dtype=np.uint8),    # [1, 256, 256, 3]
            'img_aligned': np.array([img_aligned], dtype=np.uint8),    # [1, H, W, 3]
            'parsing_aligned': parsing_mask_aligned[None],              # [1, 512, 512]
            'shape': recon_dict['shape'],                               # [1, D_shape]
            'exp': recon_dict['exp'],                                   # [1, D_exp]
            'head_pose': recon_dict['head_pose'],                       # [1, 3]
            'jaw_pose': recon_dict['jaw_pose'],                         # [1, 3]
            'tex': recon_dict['tex'],                                   # [1, D_tex]
            'light': recon_dict['light'],                               # [1, 9, 3]
            'blendshape_scores': blend_scores[None],                    # [1, 52]
            'gt_landmarks': lmks_68_resized[None].astype(np.float32),   # [1, 68, 2] - SPLINE LANDMARKS!
            'gt_eye_landmarks': lmks_eyes_resized[None].astype(np.float32),  # [1, 10, 2]
        }

        if self.use_ear_landmarks:
            in_dict['gt_ear_landmarks'] = ear_landmarks[None]

        return in_dict

    def run_keyframe_with_spline_landmarks(
        self,
        img: np.ndarray,
        spline_lmks_478: np.ndarray,
        realign: bool = True,
        photometric_fitting: bool = False,
        shape_code: Optional[np.ndarray] = None,
        texture: Optional[np.ndarray] = None,
        temporal_smoothing: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Run keyframe fitting using spline landmarks instead of MediaPipe on resized image.

        This ensures keyframes use the same landmark coordinate space as intermediates.

        Args:
            img: Original image [H, W, 3] uint8 RGB
            spline_lmks_478: Spline landmarks at this frame (478, 2) in original image coords
            realign: Whether to realign the image
            photometric_fitting: Whether to use photometric fitting
            shape_code: Optional pre-estimated shape code
            texture: Optional texture for photometric fitting
            temporal_smoothing: Whether to apply temporal smoothing

        Returns:
            ret_dict with fitting results, or None if failed
        """
        # Prepare in_dict using spline landmarks
        in_dict = self.prepare_keyframe_data_with_spline_landmarks(
            img=img,
            spline_lmks_478=spline_lmks_478,
            realign=realign
        )

        if in_dict is None:
            return None

        # Run fitting (same logic as run() method)
        if photometric_fitting:
            if texture is not None:
                in_dict['texture'] = texture
            face_mask_resized = []
            for i in range(len(in_dict['parsing'])):
                parsing_mask = in_dict['parsing'][i]
                _face_mask_ = get_face_mask(
                    parsing=parsing_mask,
                    keep_mouth=False,
                    keep_ears=False,
                    keep_neck=False
                )
                _face_mask_resized_ = cv2.resize(_face_mask_, (self.RENDER_SIZE, self.RENDER_SIZE))
                face_mask_resized.append(_face_mask_resized_)
            in_dict['face_mask_resized'] = np.array(face_mask_resized)
            ret_dict = self.run_fitting_photometric(
                in_dict=in_dict,
                shape_code=shape_code,
                temporal_smoothing=temporal_smoothing,
                estimate_canonical=False
            )
        else:
            ret_dict = self.run_fitting(
                in_dict=in_dict,
                shape_code=shape_code,
                temporal_smoothing=temporal_smoothing
            )

        if ret_dict is None:
            return None

        # Check for NaNs
        _, nan_status = check_nan_in_dict(ret_dict)
        if nan_status:
            return None

        # Add additional data to ret_dict (same as run())
        ret_dict['img'] = in_dict['img']
        ret_dict['img_aligned'] = in_dict['img_aligned']
        ret_dict['parsing'] = in_dict['parsing']
        ret_dict['parsing_aligned'] = in_dict['parsing_aligned']
        ret_dict['lmks_68'] = in_dict['gt_landmarks']
        if self.use_ear_landmarks and 'gt_ear_landmarks' in in_dict:
            ret_dict['lmks_ears'] = in_dict['gt_ear_landmarks']
        ret_dict['lmks_eyes'] = in_dict['gt_eye_landmarks']
        ret_dict['blendshape_scores'] = in_dict['blendshape_scores']

        return ret_dict

    def _render_from_params(self, params, frame_img):
        """Render FLAME model from a parameter dict and return dict with rendered images.

        Takes raw FLAME params (as numpy arrays) and an input image, runs the FLAME
        forward pass + rendering pipeline, and returns a complete ret_dict with
        img, img_rendered, shape_rendered, mesh_rendered keys suitable for visualization.
        """
        with torch.no_grad():
            # Convert params to tensors
            shape = torch.from_numpy(params['shape']).float().to(self.device)
            exp = torch.from_numpy(params['exp']).float().to(self.device)
            head_pose = torch.from_numpy(params['head_pose']).float().to(self.device)
            jaw_pose = torch.from_numpy(params['jaw_pose']).float().to(self.device)
            eye_pose = torch.from_numpy(params.get('eye_pose',
                        np.zeros([1, 6], dtype=np.float32))).float().to(self.device)
            tex = torch.from_numpy(params['tex']).float().to(self.device)
            light = torch.from_numpy(params['light']).float().to(self.device)
            cam = torch.from_numpy(params['cam']).float().to(self.device)
            fov = torch.from_numpy(params['fov']).float().to(self.device)

            # Build camera intrinsics
            focal = fov_to_focal(fov, self.H)
            Ks = build_intrinsics(focal, self.H)

            # Convert cam euler angles to rotation vectors for projection
            from utils.graphics_utils import euler_angles_to_rotation_vector
            cam_rotvec = cam.clone()
            cam_rotvec[:, :3] = euler_angles_to_rotation_vector(cam[:, :3])

            # FLAME forward pass
            vertices, _, _ = self.flame(
                shape_params=shape,
                expression_params=exp,
                head_pose_params=head_pose,
                jaw_pose_params=jaw_pose,
                eye_pose_params=eye_pose
            )

            # Project to screen
            verts_clip = batch_perspective_projection(
                verts=vertices, camera_pose=cam_rotvec,
                K=Ks, image_size=self.H, near=self.znear, far=self.zfar)
            verts_ndc_3d = batch_verts_clip_to_ndc(verts_clip)
            verts_screen_3d = batch_verts_ndc_to_screen(verts_ndc_3d, image_size=self.H)
            landmarks_3d_screen = self.flame.seletec_3d68(verts_screen_3d).detach().cpu().numpy()
            landmarks_2d_screen = landmarks_3d_screen[:, :, :2]
            verts_screen_2d = verts_screen_3d.detach().cpu().numpy()
            eye_landmarks2d_screen = verts_screen_2d[:, self.R_EYE_INDICES + self.L_EYE_INDICES, :]
            ear_landmarks2d_screen = verts_screen_2d[:, self.R_EAR_INDICES + self.L_EAR_INDICES, :]

            # Prepare input image for visualization
            img_resized = cv2.resize(frame_img, (self.RENDER_SIZE, self.RENDER_SIZE))
            in_dict = {'img_resized': np.expand_dims(img_resized, 0)}

            # Geometric rendering (shape overlay + landmarks)
            rendered_mesh_shape_img, rendered_mesh_shape = \
                prepare_batch_visualized_results(
                    vertices, self.faces, in_dict, verts_ndc_3d, self.RENDER_SIZE,
                    landmarks_2d_screen, eye_landmarks2d_screen, ear_landmarks2d_screen)

            # Textured rendering
            texture = torch.clamp(self.flametex(tex), 0.0, 1.0)
            rendered_output = self.flame_texture_render(vertices, verts_ndc_3d, texture, light)
            rendered_textured = rendered_output['images'][:, :3, :, :]
            rendered_textured = rendered_textured.permute(0, 2, 3, 1).detach().cpu().numpy()
            rendered_textured = np.clip(rendered_textured * 255, 0, 255).astype(np.uint8)

        # Build complete ret_dict
        ret_dict = dict(params)  # copy all original params
        ret_dict['img'] = np.expand_dims(img_resized, 0)
        ret_dict['img_rendered'] = rendered_mesh_shape_img
        ret_dict['shape_rendered'] = rendered_mesh_shape
        ret_dict['mesh_rendered'] = rendered_textured
        ret_dict['K'] = Ks.detach().cpu().numpy()
        return ret_dict

    def _render_textured_mesh(self, params):
        """Render textured mesh from FLAME parameters.

        Args:
            params: Dict with shape, exp, head_pose, jaw_pose, eye_pose, tex, light, cam, fov

        Returns:
            np.ndarray: [H, W, 3] RGB uint8 textured mesh render, or None if failed
        """
        required_keys = ['shape', 'exp', 'head_pose', 'jaw_pose', 'tex', 'light', 'cam', 'fov']
        if not all(k in params for k in required_keys):
            return None

        with torch.no_grad():
            # Convert params to tensors
            shape = torch.from_numpy(params['shape']).float().to(self.device)
            exp = torch.from_numpy(params['exp']).float().to(self.device)
            head_pose = torch.from_numpy(params['head_pose']).float().to(self.device)
            jaw_pose = torch.from_numpy(params['jaw_pose']).float().to(self.device)
            eye_pose = torch.from_numpy(params.get('eye_pose',
                        np.zeros([1, 6], dtype=np.float32))).float().to(self.device)
            tex = torch.from_numpy(params['tex']).float().to(self.device)
            light = torch.from_numpy(params['light']).float().to(self.device)
            cam = torch.from_numpy(params['cam']).float().to(self.device)
            fov = torch.from_numpy(params['fov']).float().to(self.device)

            # Build camera intrinsics
            focal = fov_to_focal(fov, self.H)
            Ks = build_intrinsics(focal, self.H)

            # Convert cam euler angles to rotation vectors
            cam_rotvec = cam.clone()
            cam_rotvec[:, :3] = euler_angles_to_rotation_vector(cam[:, :3])

            # FLAME forward pass
            vertices, _, _ = self.flame(
                shape_params=shape,
                expression_params=exp,
                head_pose_params=head_pose,
                jaw_pose_params=jaw_pose,
                eye_pose_params=eye_pose
            )

            # Project to NDC for rendering
            verts_clip = batch_perspective_projection(
                verts=vertices, camera_pose=cam_rotvec,
                K=Ks, image_size=self.H, near=self.znear, far=self.zfar)
            verts_ndc_3d = batch_verts_clip_to_ndc(verts_clip)

            # Textured rendering
            texture = torch.clamp(self.flametex(tex), 0.0, 1.0)
            rendered_output = self.flame_texture_render(vertices, verts_ndc_3d, texture, light)
            rendered = rendered_output['images'][:, :3, :, :]
            rendered = rendered.permute(0, 2, 3, 1).detach().cpu().numpy()
            rendered = np.clip(rendered * 255, 0, 255).astype(np.uint8)

        return rendered[0]

    def _save_visualization(self, ret_dict, output_dir, filename, global_frame_idx=None):
        """Helper to save visualization images.

        Saves:
        - Untextured mesh to output/imgs/{global_frame_idx:06d}.jpg
        - Textured mesh to output/imgs_texture/{global_frame_idx:06d}.jpg

        Args:
            ret_dict: Dict with shape_rendered and optionally mesh_rendered
            output_dir: Base output directory (e.g., flame_fitting/)
            filename: Legacy filename (unused, kept for compatibility)
            global_frame_idx: Sequential frame index for output naming
        """
        with torch.no_grad():
            if global_frame_idx is None:
                return

            # Save untextured mesh to output/imgs/
            if 'shape_rendered' in ret_dict:
                mesh = ret_dict['shape_rendered'][0]
                mesh = np.clip(mesh, 0, 255).astype(np.uint8)
                mesh_bgr = cv2.cvtColor(mesh, cv2.COLOR_RGB2BGR)
                imgs_dir = output_dir.parent / 'imgs'
                imgs_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(imgs_dir / f'{global_frame_idx:06d}.jpg'), mesh_bgr)

            # Save textured mesh to output/imgs_texture/
            imgs_texture_dir = output_dir.parent / 'imgs_texture'
            imgs_texture_dir.mkdir(parents=True, exist_ok=True)

            if 'mesh_rendered' in ret_dict:
                # Use cached textured render
                mesh_tex = ret_dict['mesh_rendered'][0]
            else:
                # Render textured mesh on-the-fly (for intermediates)
                mesh_tex = self._render_textured_mesh(ret_dict)

            if mesh_tex is not None:
                mesh_tex = np.clip(mesh_tex, 0, 255).astype(np.uint8)
                mesh_tex_bgr = cv2.cvtColor(mesh_tex, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(imgs_texture_dir / f'{global_frame_idx:06d}.jpg'), mesh_tex_bgr)

            # Save IWE images (contrast maximisation event accumulation)
            for iwe_key, subdir in [('iwe_first', 'iwe/before'), ('iwe_last', 'iwe/after')]:
                iwe_arr = ret_dict.get(iwe_key)
                if iwe_arr is not None and iwe_arr.ndim == 2:
                    iwe_dir = output_dir.parent / subdir
                    iwe_dir.mkdir(parents=True, exist_ok=True)
                    iwe_vis = np.abs(iwe_arr)
                    mx = iwe_vis.max()
                    if mx > 1e-8:
                        iwe_vis = (iwe_vis / mx * 255).astype(np.uint8)
                    else:
                        iwe_vis = iwe_vis.astype(np.uint8)
                    cv2.imwrite(str(iwe_dir / f'{global_frame_idx:06d}.jpg'), iwe_vis)

    # -----------------
    # Video Tracking
    # -----------------
    def track_video_sequence(
        self,
        frames: List[np.ndarray],
        output_dir: Union[str, Path],
        photometric_fitting: bool = False,
        batch_size: int = 16,
        realign: bool = True
    ) -> None:
        """Placeholder implementation"""
        pass
