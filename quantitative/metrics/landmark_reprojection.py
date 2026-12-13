"""
This is a FAIR metric because it compares to actual image landmarks,
not to another method's interpretation (like DECA baseline).
"""

import numpy as np
import cv2
import torch
from typing import Dict, Optional, Tuple
from pathlib import Path


def detect_mediapipe_landmarks(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect 68 facial landmarks using MediaPipe.

    Args:
        image: RGB image, shape (H, W, 3)

    Returns:
        landmarks: Shape (68, 2) in pixel coordinates, or None if detection fails
    """
    import mediapipe as mp

    mp_face_mesh = mp.solutions.face_mesh

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:
        results = face_mesh.process(image)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]

        # MediaPipe to 68-point mapping (subset of 478 points)
        # Standard 68-point landmark indices from MediaPipe's 478
        mp_to_68 = [
            # Jaw (0-16): 17 points
            162, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365,
            # Right eyebrow (17-21): 5 points
            70, 63, 105, 66, 107,
            # Left eyebrow (22-26): 5 points
            336, 296, 334, 293, 300,
            # Nose (27-35): 9 points
            168, 6, 197, 195, 5, 4, 1, 19, 94,
            # Right eye (36-41): 6 points
            33, 160, 158, 133, 153, 144,
            # Left eye (42-47): 6 points
            362, 385, 387, 263, 373, 380,
            # Outer lip (48-59): 12 points
            61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
            # Inner lip (60-67): 8 points
            78, 82, 13, 312, 308, 317, 14, 87,
        ]

        # Verify we have exactly 68 points
        assert len(mp_to_68) == 68, f"Expected 68 landmarks, got {len(mp_to_68)}"

        h, w = image.shape[:2]
        landmarks = np.zeros((68, 2), dtype=np.float32)

        for i, mp_idx in enumerate(mp_to_68):
            if i >= 68:
                break
            if mp_idx < len(face_landmarks.landmark):
                lm = face_landmarks.landmark[mp_idx]
                landmarks[i] = [lm.x * w, lm.y * h]

        return landmarks


def project_flame_landmarks(
    npz_path: str,
    image_shape: Tuple[int, int],
    device: str = 'cuda:0'
) -> Optional[np.ndarray]:
    """
    Project FLAME 3D landmarks to 2D using stored camera parameters.

    Args:
        npz_path: Path to NPZ file with FLAME params and camera
        image_shape: (H, W) of the target image
        device: Torch device

    Returns:
        landmarks_2d: Shape (68, 2) in pixel coordinates
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from submodules.flame_lib.FLAME import FLAME
    from utils.config import load_config
    import json

    data = np.load(npz_path, allow_pickle=True)

    # Check if we have pre-computed 2D landmarks
    if 'lmks_68' in data.files:
        lmks = data['lmks_68']
        if lmks.ndim == 3:
            lmks = lmks[0]  # Remove batch dim
        # Convert from normalized to pixel coords if needed
        if lmks.max() <= 1.0:
            h, w = image_shape
            lmks = lmks * np.array([w, h])
        return lmks

    # Otherwise, reconstruct from FLAME and project
    config_path = Path(__file__).parent.parent.parent / 'config.json'
    with open(config_path) as f:
        cfg = json.load(f)

    project_root = Path(__file__).parent.parent.parent

    class FLAMEConfig:
        def __init__(self):
            self.flame_model_path = str(project_root / cfg['flame_model_path'])
            self.flame_lmk_embedding_path = str(project_root / cfg['flame_lmk_embedding_path'])
            self.shape_params = 300
            self.expression_params = 100

    flame = FLAME(FLAMEConfig()).to(device)
    flame.eval()

    with torch.no_grad():
        # Load params
        shape = torch.from_numpy(data['shape']).float().to(device)
        exp = torch.from_numpy(data['exp']).float().to(device)
        head_pose = torch.from_numpy(data['head_pose']).float().to(device)
        jaw_pose = torch.from_numpy(data['jaw_pose']).float().to(device)
        neck_pose = torch.from_numpy(data['neck_pose']).float().to(device) if 'neck_pose' in data.files else torch.zeros(1, 3).to(device)
        eye_pose = torch.from_numpy(data['eye_pose']).float().to(device) if 'eye_pose' in data.files else torch.zeros(1, 6).to(device)

        # Get 3D landmarks
        _, landmarks_3d, _ = flame(
            shape_params=shape,
            expression_params=exp,
            head_pose_params=head_pose,
            jaw_pose_params=jaw_pose,
            neck_pose_params=neck_pose,
            eye_pose_params=eye_pose,
        )

        landmarks_3d = landmarks_3d[0].cpu().numpy()  # (68, 3)

        # Project using camera
        if 'cam' in data.files and 'K' in data.files:
            cam = data['cam'].flatten()
            K = data['K']
            if K.ndim == 3:
                K = K[0]

            # cam format: [scale, tx, ty, tz, rx, ry] or similar
            # This depends on your camera model
            # For now, use simple projection
            fov = data['fov'].item() if 'fov' in data.files else 12.0
            h, w = image_shape

            # Simple perspective projection
            f = w / (2 * np.tan(np.radians(fov) / 2))
            cx, cy = w / 2, h / 2

            # Apply camera transform (simplified)
            z = landmarks_3d[:, 2] + cam[3] if len(cam) > 3 else landmarks_3d[:, 2] + 0.5
            x = landmarks_3d[:, 0] + cam[1] if len(cam) > 1 else landmarks_3d[:, 0]
            y = landmarks_3d[:, 1] + cam[2] if len(cam) > 2 else landmarks_3d[:, 1]

            landmarks_2d = np.zeros((68, 2))
            landmarks_2d[:, 0] = f * x / z + cx
            landmarks_2d[:, 1] = f * y / z + cy

            return landmarks_2d

    return None


def landmark_reprojection_error(
    detected_lmks: np.ndarray,
    projected_lmks: np.ndarray,
    image_shape: Tuple[int, int],
    normalize: bool = True
) -> Dict[str, float]:
    """
    Compute landmark reprojection error metrics.

    Args:
        detected_lmks: Detected landmarks, shape (68, 2)
        projected_lmks: Projected landmarks, shape (68, 2)
        image_shape: (H, W) for normalization
        normalize: If True, normalize by inter-ocular distance

    Returns:
        Dict with error metrics
    """
    # Per-landmark L2 distance
    diff = detected_lmks - projected_lmks
    distances = np.sqrt(np.sum(diff ** 2, axis=1))

    # Normalized Mean Error (NME)
    if normalize:
        # Inter-ocular distance (outer eye corners: 36 and 45)
        left_eye = detected_lmks[36]
        right_eye = detected_lmks[45]
        iod = np.linalg.norm(right_eye - left_eye)
        if iod < 1e-6:
            iod = 1.0
        nme = np.mean(distances) / iod
    else:
        h, w = image_shape
        diag = np.sqrt(h**2 + w**2)
        nme = np.mean(distances) / diag

    return {
        'landmark_nme': nme,  # Normalized mean error
        'landmark_rmse_px': np.sqrt(np.mean(distances ** 2)),  # RMSE in pixels
        'landmark_mae_px': np.mean(distances),  # MAE in pixels
        'landmark_max_px': np.max(distances),  # Max error in pixels
    }


def compute_reprojection_for_frame(
    image_path: str,
    npz_path: str,
    device: str = 'cuda:0'
) -> Optional[Dict[str, float]]:
    """
    Compute reprojection error for a single frame.

    Args:
        image_path: Path to original RGB image
        npz_path: Path to NPZ file with FLAME params
        device: Torch device

    Returns:
        Dict with metrics, or None if detection fails
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        return None
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    # Detect landmarks on original image
    detected = detect_mediapipe_landmarks(image_rgb)
    if detected is None:
        return None

    # Project FLAME landmarks
    projected = project_flame_landmarks(npz_path, (h, w), device)
    if projected is None:
        return None

    # Compute error
    return landmark_reprojection_error(detected, projected, (h, w))
